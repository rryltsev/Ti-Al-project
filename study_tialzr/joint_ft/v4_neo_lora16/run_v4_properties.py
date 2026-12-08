"""Paired bulk and gamma property panel on the validation-locked Neo exports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "property_inputs"
RESULTS = ROOT / "property_results"
SELECTION = ROOT / "selection"
BULK = INPUTS / "references/benchmark.json"
GAMMA = INPUTS / "gamma/spec.json"
NAMES = ("pretrained", "lora16")
EXPECTED = {
    BULK: "6ad4a0ff9d75defd11e17b0dc50e0560639fb624cf891f29f487a97fb46c82e1",
    GAMMA: "bca417a6c6a48d18747573d11afca448a9207d028d7377b9b5a3ec55b9dcb7c7",
    INPUTS / "run_properties.py": "defd1f9a05a54978a292143de75b79c4779c090f729671130c1371381af63a03",
    INPUTS / "run_gamma.py": "d762e9b98176fb94456767eb19853df57a265f29acfca5a661db23191235e632",
}
sys.path.insert(0, str(INPUTS))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def check_inputs():
    for path, digest in EXPECTED.items():
        if sha(path) != digest:
            raise ValueError(f"Changed historical benchmark input: {path}")
    phases = load(BULK)["phases"]
    gamma = load(GAMMA)
    if (len({p["id"] for p in phases}) != 17 or sum("Cij_GPa" in p for p in phases) != 12
            or len({c["id"] for c in gamma["cases"]}) != 6):
        raise ValueError("Unexpected benchmark panel")
    for phase in phases:
        if sha(BULK.parent / phase["structure_file"]) != phase["structure_sha256"]:
            raise ValueError(f"Geometry changed for {phase['id']}")
    if sha(GAMMA.parent / gamma["input_file"]) != gamma["input_sha256"]:
        raise ValueError("Gamma input coordinates changed")


def verified_model(name):
    lock = load(SELECTION / "selection.json")
    if lock["selected"] not in NAMES:
        raise ValueError("Validation selection is missing")
    receipt = load(SELECTION / f"{name}-acceptance.json")
    model = Path(receipt["model"]).resolve(strict=True)
    if model.suffix != ".pt2" or receipt["passed"] is not True or receipt["freeze_triton_level"] != 2:
        raise ValueError(f"No accepted frozen Triton2 export for {name}")
    digest = receipt["model_sha256"]
    if (sha(model) != digest or lock["candidate_sha256"][name] != digest
            or sha(SELECTION / "selected.pt2") != lock["selected_sha256"]
            or lock["selected_sha256"] != lock["candidate_sha256"][lock["selected"]]):
        raise ValueError(f"Export hash changed for {name}")
    if name == "pretrained" and receipt["source_sha256"] != "fd7f34ae28f921201e4a0328ddf56179892752084f8363e7796038201471c989":
        raise ValueError("Baseline is not the historical OMat24 Neo checkpoint")
    return model, receipt


def predict(name):
    from importlib.metadata import version

    import torch
    from deepmd.calculator import DP
    import run_gamma
    import run_properties as bulk
    from gamma_continuation import continue_gamma

    model, receipt = verified_model(name)
    flags = {"DP_TRITON_INFER": "2", "DP_TF32_INFER": "0", "DP_AMP_INFER": "0", "DP_COMPILE_INFER": "0"}
    if any(os.environ.get(k) != v for k, v in flags.items()):
        raise ValueError("Inference flags differ from the accepted runtime")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != receipt["gpu"] or "A100" not in receipt["gpu"]:
        raise ValueError("Allocated GPU differs from export acceptance")
    if any(version(k) != v for k, v in receipt.get("versions", {}).items()):
        raise ValueError("Package versions differ from export acceptance")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    calculator = DP(model=str(model))
    RESULTS.mkdir(exist_ok=True)
    target = RESULTS / f"{name}-bulk.json"
    spec = load(BULK)
    signature = dict(reference_sha256=sha(BULK), driver_sha256=sha(bulk.__file__),
                     model_sha256=receipt["model_sha256"], amplitudes=list(bulk.AMPLITUDES))
    result = load(target) if target.exists() else dict(**signature, phases=[], errors=[])
    if any(result[k] != v for k, v in signature.items()):
        raise ValueError(f"Previous calculations have a different model or protocol: {target}")
    previous = {row["id"]: row for row in result["phases"]}
    errors = {row["id"]: row for row in result["errors"]}
    for phase in spec["phases"]:
        cid = phase["id"]
        if cid in previous and cid not in errors:
            continue
        start = time.monotonic()
        try:
            row = bulk.run_phase(phase, BULK.parent, calculator)
            errors.pop(cid, None)
        except Exception as exc:
            row = dict(id=cid, status="error", exception=type(exc).__name__, message=str(exc))
            errors[cid] = dict(**row, traceback=traceback.format_exc())
        row["elapsed_s"] = time.monotonic() - start
        previous[cid] = row
        result["phases"] = [previous[p["id"]] for p in spec["phases"] if p["id"] in previous]
        result["errors"] = list(errors.values())
        bulk.add_formation(spec, result["phases"])
        bulk.dump(target, result)
        print(name, phase["id"], row.get("relax_converged", row.get("status")), flush=True)
    gamma = RESULTS / f"{name}-gamma.json"
    run_gamma.benchmark(calculator, GAMMA, gamma, "DPA4-neo/" + receipt["model_sha256"])
    continue_gamma(calculator, GAMMA, gamma)


def score():
    import score_properties as bulk
    from run_properties import dump

    summary = {}
    scores = {}
    spec = load(BULK)
    for name in NAMES:
        _, receipt = verified_model(name)
        phases = load(RESULTS / f"{name}-bulk.json")
        gamma = load(RESULTS / f"{name}-gamma.json")
        if (phases["model_sha256"] != receipt["model_sha256"] or phases["reference_sha256"] != sha(BULK)
                or phases["driver_sha256"] != sha(INPUTS / "run_properties.py")
                or gamma["model_id"] != "DPA4-neo/" + receipt["model_sha256"]
                or gamma["driver_sha256"] != sha(INPUTS / "run_gamma.py") or gamma["spec_sha256"] != sha(GAMMA)):
            raise ValueError(f"Output provenance differs from the accepted {name} export or inputs")
        rows = phases["phases"]
        if ([r["id"] for r in rows] != [p["id"] for p in spec["phases"]]
                or [r["id"] for r in gamma["cases"]] != [p["id"] for p in load(GAMMA)["cases"]]):
            raise ValueError(f"Incomplete or duplicate {name} results")
        records = {r["id"]: r for r in rows}
        scores[name] = bulk.collect(spec, records)
        summary[name] = dict(model_sha256=receipt["model_sha256"], phases=len(rows),
                             converged=sum(bool(r.get("relax_converged")) for r in rows),
                             accepted_phases=sum(bool(bulk.stable(r)) for r in rows),
                             elastic_references=sum("Cij_GPa" in p for p in spec["phases"]),
                             accepted_elastic=sum("C_RMSE_GPa" in r for r in scores[name].values()),
                             positive_definite_elastic=sum(r.get("min_eigen_GPa", 0) > 0
                                 for r in scores[name].values() if "C_RMSE_GPa" in r),
                             gamma_requested=len(gamma["cases"]),
                             gamma_accepted=sum(r["converged"] and r["gamma_metric_plausible"] for r in gamma["cases"]),
                             runtime_errors=[r["id"] for r in phases["errors"]])
    bulk.write(RESULTS / "properties_by_phase.csv",
               [dict(model=name, **r) for name in NAMES for r in scores[name].values()])
    bulk.write(RESULTS / "property_comparison.csv", bulk.compare(spec, scores["pretrained"], scores["lora16"]))
    cmd = [sys.executable, str(INPUTS / "score_gamma.py"), "--spec", str(GAMMA),
           "--out", str(RESULTS / "gamma_comparison.json")]
    for name in NAMES:
        cmd.extend(["--run", name, str(RESULTS / f"{name}-gamma.json")])
    subprocess.run(cmd, check=True)
    dump(RESULTS / "summary.json", dict(selected=load(SELECTION / "selection.json")["selected"],
         candidates=summary, benchmark_sha256=sha(BULK), gamma_spec_sha256=sha(GAMMA)))
    print(json.dumps(summary, indent=2), flush=True)
    if any(s["runtime_errors"] for s in summary.values()):
        raise RuntimeError("Runtime failures recorded in the property tables")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", *NAMES, "score"))
    args = parser.parse_args()
    check_inputs()
    if args.stage in NAMES:
        predict(args.stage)
    elif args.stage == "score":
        score()
    else:
        print("Verified the historical inputs for 17 relaxations, 12 elastic tensors and 6 gamma cells.")
