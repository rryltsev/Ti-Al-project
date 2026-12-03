import json
import os
from pathlib import Path
import sys
from backend import native,calculator,sha
from run_properties import benchmark

name=sys.argv[1]
spec=Path("references/benchmark.json")
phases=json.loads(spec.read_text())["phases"]
number=int(os.environ.get("PROPERTY_SHARDS",4))
shard=int(os.environ.get("SLURM_ARRAY_TASK_ID","0"))
os.environ["TIALZR_PHASE_IDS"]=",".join(p["id"] for p in phases[shard::number])
checkpoint=None
if name=="finetuned":
    lock=json.loads(Path("selection.json").read_text())
    folder=Path("models")/lock["best_finetuned"]
    for file,digest in lock["best_finetuned_hashes"].items():
        assert sha(folder/file)==digest
    checkpoint=folder/"checkpoint"
calc=calculator(native(checkpoint))
benchmark(calc,spec,f"properties/{name}-{shard}.json")
