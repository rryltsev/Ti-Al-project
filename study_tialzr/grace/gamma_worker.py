import json
import os
from pathlib import Path
import sys
from backend import native,calculator,sha

sys.path.insert(0,str(Path("gamma_lattice").resolve()))
from run_gamma import benchmark

name=sys.argv[1]
spec=Path("gamma_lattice/spec.json")
case=json.loads(spec.read_text())["cases"][int(os.environ["SLURM_ARRAY_TASK_ID"])]["id"]
checkpoint=None
if name=="finetuned":
    lock=json.loads(Path("selection.json").read_text())
    folder=Path("models")/lock["best_finetuned"]
    for k,v in lock["best_finetuned_hashes"].items():
        assert sha(folder/k)==v
    checkpoint=folder/"checkpoint"
target=Path("gamma_results")/f"{name}-{case}.json"
target.parent.mkdir(exist_ok=True)
benchmark(calculator(native(checkpoint)),spec,target,"GRACE/"+name,ids=[case])
