"""Recheck the locked winning export on the validation job's native training probes."""
import json
from pathlib import Path
import os
import numpy as np
import torch
from ase.io import iread
from deepmd.calculator import DP
from evaluate import checksum,geometry_probes,prediction

root=Path(os.environ["SLURM_SUBMIT_DIR"])
model=root/"winner.pt2"
chosen=json.loads((root/"selection.json").read_bytes())["winner"]
ac=json.loads((root/"acceptance.json").read_bytes())
ref=json.loads((root/"reference.json").read_bytes())
assert ac["passed"] and ac["model_sha256"]==chosen["model_sha256"]==checksum(model)
assert ref.get("source_sha256",ref.get("sha256"))==ac["source_sha256"]==chosen["source_sha256"]
assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==ac["gpu"] and os.environ["DP_TRITON_INFER"]=="2"
probes=root/"data/train.extxyz"
assert checksum(probes)==ref["geometry_file_sha256"]
frames={a.info["config_id"]:a for a in [*iread(probes,format="extxyz"),*geometry_probes(probes)]}
calc=DP(model=str(model))
errors=[]
for row in ref["rows"]:
    a=frames[row["id"]]
    e,f,s=prediction(calc,a)
    delta=[abs(e-row["e"])/len(a),float(np.abs(f-row["f"]).max()),float(np.abs(s-row["s"]).max())]
    errors.append(dict(id=row["id"],residual=delta))
assert len(errors)>=5 and all(all(v<=lim for v,lim in zip(r["residual"],(1e-5,2e-4,1e-6))) for r in errors)
Path("warmup.json").write_text(json.dumps(dict(passed=True,selected=chosen["step"],model_sha256=checksum(model),
    rows=errors,source_sha256=chosen["source_sha256"]),indent=2)+"\n")
