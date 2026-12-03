"""Run each historical Ti-Al-Zr benchmark with a single accepted CPU export."""
import argparse
import json
import os
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

from ase.io import iread
from deepmd.calculator import DP
from evaluate_panel import digest, prediction
from gamma_continuation import continue_gamma
import run_gamma
import run_properties


SPLITS = {"train": 332, "validation": 91, "test": 91, "legacy_test": 49}


def predict_panel(calculator, data, output, expected):
    seen = set()
    tmp = output.with_suffix(".partial")
    with tmp.open("w") as stream:
        for frame in iread(data, format="extxyz"):
            cid = frame.info["config_id"]
            if cid in seen or frame.calc is not None:
                raise ValueError(f"Duplicate or labelled pilot geometry {cid}")
            seen.add(cid)
            energy, forces, stress = prediction(calculator, frame)
            stream.write(json.dumps(dict(config_id=cid, energy_eV=float(energy), forces_eV_A=forces.tolist(),
                                         stress_eV_A3=stress.tolist()), separators=(",", ":"))+"\n")
    if len(seen) != expected:
        raise ValueError(f"Unexpected panel length {data}: {len(seen)}")
    tmp.replace(output)


def main(name):
    root = Path(__file__).resolve().parent
    acceptance_path = root / "models" / f"{name}-acceptance.json"
    acceptance = json.loads(acceptance_path.read_bytes())
    model_path = root / "models" / f"{name}.pt2"
    if not acceptance["passed"] or digest(model_path) != acceptance["model_sha256"]:
        raise ValueError(f"Unverified export {model_path}")
    if acceptance["host"] != platform.node() or acceptance["machine"] != platform.machine():
        raise ValueError("This AOT CPU export requires acceptance on the allocated machine")
    if acceptance["device"] != "cpu" or os.environ["CUDA_VISIBLE_DEVICES"] != "":
        raise ValueError("CPU allocation required")
    if any(os.environ[k] != v for k,v in acceptance["flags"].items()):
        raise ValueError("Runtime flags differ from export acceptance")
    if any(version(k) != v for k,v in acceptance["versions"].items()):
        raise ValueError("Runtime package versions differ from export acceptance")
    model = DP(model=str(model_path))
    if os.environ.get("TIALZR_PHASE_IDS"):
        raise ValueError("All pilot phases must be evaluated")
    for split, count in SPLITS.items():
        predict_panel(model, root / "data" / f"{split}.extxyz", Path(f"{name}-{split}.jsonl"), count)
        print(name, split, count, flush=True)
    spec = root / "references" / "benchmark.json"
    properties = run_properties.benchmark(model, spec, Path(f"{name}-properties.json"))
    phases = [p["id"] for p in properties["phases"]]
    expected_phases = [p["id"] for p in json.loads(spec.read_bytes())["phases"]]
    if phases != expected_phases or len(phases) != 17:
        raise ValueError("Incomplete property benchmark")
    spec = root / "gamma" / "spec.json"
    output = Path(f"{name}-gamma.json")
    gamma = run_gamma.benchmark(model, spec, output, acceptance["model_sha256"])
    if [r["id"] for r in gamma["cases"]] != [s["id"] for s in json.loads(spec.read_bytes())["cases"]]:
        raise ValueError("Incomplete gamma benchmark")
    shutil.copyfile(output, output.with_name(f"{name}-gamma-initial.json"))
    continue_gamma(model, spec, output)
    gamma = json.loads(output.read_bytes())
    receipt = dict(acceptance_sha256=digest(acceptance_path), model_sha256=digest(model_path), job=os.environ["SLURM_JOB_ID"],
                   name=name, host=platform.node(), driver_sha256=digest(Path(__file__)), phases=phases, n_panels=SPLITS,
                   versions=acceptance["versions"], gamma_case_ids=[r["id"] for r in gamma["cases"]],
                   gamma_continued=[r["id"] for r in gamma["cases"] if "continuation" in r])
    Path(f"{name}-receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("pretrained","finetuned"))
    main(parser.parse_args().name)
