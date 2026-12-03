"""Compare an accepted frozen model to its archived probes, or run the six gamma cases."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from deepmd.calculator import DP
from evaluate import checksum, geometry_probes, prediction
from gamma_continuation import continue_gamma
from run_gamma import benchmark


action, candidate = sys.argv[1:]
if action not in ("warmup", "warmup_gamma"):
    raise ValueError(action)
root = Path(os.environ["SLURM_SUBMIT_DIR"])
accepted = json.loads((root/f"accepted/{candidate}-acceptance.json").read_text())
local = root/f"models/{candidate}.pt2"
model = local if local.is_file() else Path(accepted["model"])
if (not accepted["passed"] or accepted["freeze_triton_level"] != 2 or
        checksum(model) != accepted["model_sha256"] or not str(model).endswith(".pt2")):
    raise ValueError("Invalid accepted frozen model")
torch.cuda.init()
gpu_names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("Allocated GPU", gpu_names, "Slurm GPU IDs", os.environ.get("SLURM_JOB_GPUS"),
      "CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
if gpu_names != [accepted["gpu"]]:
    raise ValueError(f"GPU differs from acceptance: observed {gpu_names}, expected {[accepted['gpu']]}")
if os.environ["DP_TRITON_INFER"] != "2" or any(os.environ[k] != "0" for k in ("DP_AMP_INFER", "DP_TF32_INFER")):
    raise ValueError("Frozen inference environment differs from acceptance")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
calculator = DP(model=str(model.resolve()))
def warmup():
    native = json.loads((root/f"accepted/{candidate}-reference.json").read_text())
    geometry = root/"acceptance-probes.extxyz"
    if (checksum(geometry) != native["geometry_file_sha256"] or native["sha256"] != accepted["source_sha256"]
            or native["gpu"] != accepted["gpu"]):
        raise ValueError("Invalid original reference")
    limits = accepted["limits"]
    rows = []
    for a, row in zip(geometry_probes(geometry), native["rows"], strict=True):
        if a.info["config_id"] != row["id"]:
            raise ValueError("Probe ID changed")
        energy, force, stress = prediction(calculator, a)
        errors = {"energy_eV_per_atom": abs(energy-row["e"])/len(a),
                  "force_max_eV_per_A": float(np.max(np.abs(force-row["f"]))),
                  "stress_max_eV_per_A3": float(np.max(np.abs(stress-row["s"])))}
        rows.append({"id": row["id"], "errors": errors})
    passed = all(all(result["errors"][k] <= v for k,v in limits.items()) for result in rows)
    report = dict(model_sha256=checksum(model), source_sha256=native["sha256"], gpu=torch.cuda.get_device_name(),
                  passed=passed, original_acceptance_job=accepted["job"], limits=limits, rows=rows)
    Path(f"{candidate}-warmup.json").write_text(json.dumps(report, indent=2))
    if not passed:
        raise RuntimeError("Frozen model did not replicate native reference")


warmup()
if action == "warmup_gamma":
    spec = root/"gamma/spec.json"
    target = Path(f"{candidate}-gamma.json")
    benchmark(calculator, spec, target, "DPA4-Air/"+accepted["model_sha256"])
    continue_gamma(calculator, spec, target)
