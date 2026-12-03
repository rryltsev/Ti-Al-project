"""Exercise the exact staged continuation initialization on a compute node with zero updates."""
import json
import os
from pathlib import Path
import runpy
import sys

import torch
from deepmd.pt.train.training import Trainer


def verify_only(trainer):
    audit=json.loads(Path("restart-details.json").read_bytes())
    assert trainer._lora_enabled and int(audit["completed_updates"])==trainer.start_step
    assert audit["restored_optimizer_tensors"] and audit["restored_parameter_tensors"]
    assert json.loads(Path("restart-equivalence.json").read_bytes())["passed"]
    saved=torch.load(audit["checkpoint"],map_location="cpu",weights_only=True)["optimizer"]
    current=trainer.optimizer.state_dict()
    assert current["param_groups"]==saved["param_groups"],"Optimizer group ordering or hyperparameters changed"
    proof=dict(passed=True,applied_updates=0,optimizer_groups=len(current["param_groups"]),**audit)
    Path("restore-verified.json").write_text(json.dumps(proof,indent=2)+"\n")


Trainer.run=verify_only
script=Path(os.environ["SLURM_SUBMIT_DIR"])/"train.py"
sys.argv[0]=str(script)
runpy.run_path(str(script),run_name="__main__")
