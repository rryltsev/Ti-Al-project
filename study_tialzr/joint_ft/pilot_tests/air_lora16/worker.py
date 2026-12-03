"""Evaluate one already accepted merged rank-16 Air export on the historical panels."""
import json
import os
from pathlib import Path
import platform
from importlib.metadata import version

import numpy as np
import torch
from ase.io import iread
from deepmd.calculator import DP

from benchmark_common import SPLITS, predict_panel
from evaluate import checksum, prediction
from gamma_continuation import continue_gamma
import run_properties
import run_gamma


root = Path(os.environ["SLURM_SUBMIT_DIR"])
accepted = json.loads((root/"acceptance.json").read_bytes())
reference = json.loads((root/"reference.json").read_bytes())
target = json.loads((root/"target.json").read_bytes())
export = root/"lora16.pt2"
model_sha = checksum(export)
geometry = root/"acceptance-probes.extxyz"
if (not accepted["passed"] or model_sha != accepted["model_sha256"]
        or reference.get("source_sha256", reference.get("sha256")) != accepted["source_sha256"]
        or checksum(geometry) != reference.get("train_sha256", reference.get("geometry_file_sha256"))):
    raise ValueError("Invalid upstream acceptance or native probe provenance")
if any(os.environ.get(k) != v for k, v in target["flags"].items()):
    raise ValueError("Runtime inference flags differ from export acceptance")
if any(version(k) != v for k, v in accepted.get("versions", {}).items()):
    raise ValueError("Runtime package versions differ from export acceptance")
if target["device"] == "a100":
    torch.cuda.init()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != target["hardware"]:
        raise ValueError("Allocated GPU differs from export acceptance")
else:
    if platform.node() != target["hardware"] or os.environ["CUDA_VISIBLE_DEVICES"] != "":
        raise ValueError("Allocated CPU node differs from export acceptance")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model = DP(model=str(export))
frames = {a.info["config_id"]: a for a in iread(geometry, format="extxyz")}
limits = dict(energy_eV_per_atom=1e-5, force_max_eV_per_A=2e-4, stress_max_eV_per_A3=1e-6)
checks = []
for row in reference["rows"]:
    cid = row["id"]
    if cid.endswith("/pbc_image"):
        a = frames[cid.removesuffix("/pbc_image")].copy()
        a.positions[0] += a.cell.array[0]
    else:
        a = frames[cid]
    e, f, s = prediction(model, a)
    errors = dict(energy_eV_per_atom=abs(e-row["e"])/len(a),
                  force_max_eV_per_A=float(np.max(np.abs(f-row["f"]))),
                  stress_max_eV_per_A3=float(np.max(np.abs(s-row["s"]))))
    checks.append(dict(id=cid, errors=errors))
passed = bool(checks) and all(all(row["errors"][k] <= v for k,v in limits.items()) for row in checks)
Path("lora16-warmup.json").write_text(json.dumps(dict(passed=passed, model_sha256=model_sha,
      source_sha256=accepted["source_sha256"], target=target, host=platform.node(),
      versions={k: version(k) for k in ("deepmd-kit", "torch", "ase")}, limits=limits, rows=checks), indent=2))
if not passed:
    raise RuntimeError("Accepted export did not reproduce the stored native E/F/stress")
for split, n in SPLITS.items():
    predict_panel(model, root/f"data/{split}.extxyz", Path(f"lora16-{split}.jsonl"), n)
    print(split, n, flush=True)
properties = Path("lora16-properties.json")
bulk = run_properties.benchmark(model, root/"references/benchmark.json", properties)
bulk.update(model_sha256=model_sha, errors=[])
run_properties.dump(properties, bulk)
gamma = Path("lora16-gamma.json")
run_gamma.benchmark(model, root/"gamma/spec.json", gamma, "DPA4-Air-LoRA16/"+model_sha)
continue_gamma(model, root/"gamma/spec.json", gamma)
