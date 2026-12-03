"""Verify native GPU outputs against the same merged native model on a CPU."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from ase.io import iread
from deepmd.calculator import DP
from evaluate import checksum,geometry_probes,prediction

model,reference,out=map(Path,sys.argv[1:])
assert not torch.cuda.is_available() and os.environ["DP_TRITON_INFER"]=="0"
train=Path(os.environ["SLURM_SUBMIT_DIR"])/"data/train.extxyz"
gpu=json.loads(reference.read_bytes())
assert gpu["source_sha256"]==checksum(model) and gpu["train_sha256"]==checksum(train)
atoms={a.info["config_id"]:a for a in [*iread(train,format="extxyz"),*geometry_probes(train)]}
calculator=DP(model=str(model.resolve()))
rows=[]
for r in gpu["rows"]:
    a=atoms[r["id"]]
    e,f,s=prediction(calculator,a)
    delta=[abs(e-r["e"])/len(a),float(np.abs(f-r["f"]).max()),float(np.abs(s-r["s"]).max())]
    assert all(np.isfinite(delta)) and np.all(np.array(delta)<=np.array([1e-5,2e-4,1e-6])),(r["id"],delta)
    rows.append(dict(id=r["id"],e=e,f=f.tolist(),s=s.tolist(),vs_gpu_source=delta))
assert len(rows)==len(gpu["rows"])>=5
out.write_text(json.dumps(dict(rows=rows,source_sha256=checksum(model),train_sha256=checksum(train),
                               passed=True,device="cpu"),indent=2)+"\n")
