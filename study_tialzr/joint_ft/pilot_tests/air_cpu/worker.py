"""Validate the separately frozen CPU Air export, then finish requested pilot components."""
import argparse
import json
import os
import platform
import shutil
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import numpy as np
from deepmd.calculator import DP
from evaluate import checksum, geometry_probes, prediction
from benchmark_common import predict_panel, SPLITS
from gamma_continuation import continue_gamma
import run_gamma
import run_properties


ROOT = Path(__file__).resolve().parent


def write(file, value):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(file)


def residual(row, other, n):
    return {"energy_eV_per_atom": abs(row["e"]-other["e"])/n,
            "force_max_eV_per_A": float(np.max(np.abs(np.asarray(row["f"])-other["f"]))),
            "stress_max_eV_per_A3": float(np.max(np.abs(np.asarray(row["s"])-other["s"])))}


def probe_rows(model, path, reference):
    rows = []
    for atoms, old in zip(geometry_probes(path), reference["rows"], strict=True):
        if atoms.info["config_id"] != old["id"]:
            raise ValueError("GPU/CPU probe ID mismatch")
        e, f, s = prediction(model, atoms)
        rows.append(dict(id=old["id"], n=len(atoms), e=e, f=f.tolist(), s=s.tolist()))
    return rows


def calculate(candidate, mode):
    acceptance = json.loads((ROOT/f"accepted/{candidate}-acceptance.json").read_bytes())
    original = json.loads((ROOT/f"accepted/{candidate}-reference.json").read_bytes())
    geometry = ROOT/"acceptance-probes.extxyz"
    source = Path(original["model"])
    if not acceptance["passed"] or original["sha256"] != acceptance["source_sha256"]:
        raise ValueError("Invalid A100 reference")
    if checksum(geometry) != original["geometry_file_sha256"] or checksum(source) != original["sha256"]:
        raise ValueError("Input probes or native weights have changed")
    if os.environ.get("DEVICE") != "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU target required")
    if os.environ["DP_TRITON_INFER"] != ("0" if mode == "native" else "2"):
        raise ValueError("Wrong native/export inference flags")
    if any(os.environ.get(k) != "0" for k in ("DP_AMP_INFER","DP_TF32_INFER")):
        raise ValueError("Wrong precision flags")
    native_path = Path(f"{candidate}-native.json")
    if mode == "native":
        rows = probe_rows(DP(model=str(source)), geometry, original)
        write(native_path, dict(rows=rows, source_sha256=checksum(source), probe_sha256=checksum(geometry),
                                host=platform.node(), versions={k:version(k) for k in acceptance["versions"]}))
        return
    native = json.loads(native_path.read_bytes())
    if native["host"] != platform.node() or native["source_sha256"] != original["sha256"]:
        raise ValueError("CPU reference provenance mismatch")
    if native["versions"] != acceptance["versions"]:
        raise ValueError("Software version differs from A100 acceptance")
    frozen_path = Path(f"{candidate}.pt2").resolve()
    model = DP(model=str(frozen_path))
    frozen_rows = probe_rows(model, geometry, original)
    checks = []
    for row, cpu, gpu in zip(frozen_rows, native["rows"], original["rows"], strict=True):
        checks.append(dict(id=row["id"], cpu_export_vs_cpu_native=residual(row,cpu,row["n"]),
                           cpu_export_vs_gpu_native=residual(row,gpu,row["n"]),
                           cpu_native_vs_gpu_native=residual(cpu,gpu,row["n"])))
    passed = all(errors[k] <= lim for probe in checks for key,errors in probe.items() if key != "id"
                 for k,lim in acceptance["limits"].items())
    write(Path(f"{candidate}-warmup.json"), dict(model_sha256=checksum(frozen_path),
          source_sha256=original["sha256"], original_gpu_export=acceptance["model_sha256"],
          original_acceptance_job=acceptance["job"], cpu_host=platform.node(), model_target="cpu",
          freeze_triton_level=2, limits=acceptance["limits"], passed=passed, rows=checks))
    if not passed:
        raise ValueError("CPU/GPU validation failed; stop before pilot inference")
    run_operations(candidate, model, frozen_path)


def run_operations(candidate, model, frozen_path):
    for op in json.loads((ROOT/"operations.json").read_bytes())[candidate]:
        if op == "acceptance":
            continue
        key = f"{candidate}-{op}"
        result = Path(key+(".jsonl" if op in SPLITS else ".json"))
        done = Path(key+".complete")
        if done.is_file() and result.is_file() and done.read_text().strip() == checksum(result):
            continue
        if op in SPLITS:
            predict_panel(model, ROOT/f"data/{op}.extxyz", result, SPLITS[op])
        elif op == "properties":
            spec_path = ROOT/"references/benchmark.json"
            spec = json.loads(spec_path.read_bytes())
            directory = Path(key+"-phases")
            directory.mkdir(exist_ok=True)
            rows, errors = [], []
            consecutive = 0
            for phase in spec["phases"]:
                partial = directory / (phase["id"]+".json")
                if not partial.exists():
                    start = time.monotonic()
                    try:
                        row = run_properties.run_phase(phase, spec_path.parent, model)
                        error = None
                    except Exception as exc:
                        row = dict(id=phase["id"], status="error", exception=type(exc).__name__, message=str(exc))
                        error = dict(row, traceback=traceback.format_exc())
                    row["elapsed_s"] = time.monotonic()-start
                    write(partial, dict(row=row, error=error))
                record = json.loads(partial.read_bytes())
                if record["row"]["id"] != phase["id"]:
                    raise ValueError(partial)
                rows.append(record["row"])
                if record["error"]:
                    errors.append(record["error"])
                    consecutive += 1
                    if consecutive >= 3:
                        raise RuntimeError("Three successive runtime failures; per-phase traces persisted")
                else:
                    consecutive = 0
            run_properties.add_formation(spec,rows)
            write(result, dict(reference_sha256=checksum(spec_path), driver_sha256=checksum(run_properties.__file__),
                               model_sha256=checksum(frozen_path), amplitudes=run_properties.AMPLITUDES,
                               phases=rows,errors=errors))
        elif op == "gamma":
            spec = ROOT/"gamma/spec.json"
            run_gamma.benchmark(model, spec, result, "DPA4-Air/"+checksum(frozen_path))
            initial = result.with_name(result.stem+"-initial.json")
            if not initial.exists():
                shutil.copyfile(result, initial)
            continue_gamma(model, spec, result)
        else:
            raise ValueError(op)
        done.write_text(checksum(result)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("candidate", choices=("pretrained","finetuned"))
    p.add_argument("mode",choices=("native","accepted"))
    a=p.parse_args()
    calculate(a.candidate, a.mode)
