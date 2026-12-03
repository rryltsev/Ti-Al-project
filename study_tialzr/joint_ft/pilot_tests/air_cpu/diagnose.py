"""Identify the first failing CPU probe, checking finite native-reference errors after every call."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from deepmd.calculator import DP
from evaluate import geometry_probes, prediction


root, model, native = map(Path, sys.argv[1:])
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
print("init",model,torch.__version__,torch.get_num_threads(),os.sched_getaffinity(0),flush=True)
dp = DP(model=str(model))
print("loaded",flush=True)
refs = json.loads(native.read_bytes())
for atoms, ref in zip(geometry_probes(root/"acceptance-probes.extxyz"),refs["rows"],strict=True):
    print("probe",ref["id"],len(atoms),"calling E/F/stress",flush=True)
    e,f,s = prediction(dp,atoms)
    print("returned",abs(e-ref["e"])/len(atoms),np.max(np.abs(f-ref["f"])),np.max(np.abs(s-ref["s"])),flush=True)
