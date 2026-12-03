"""Run the six experimental gamma compositions/decorations with one accepted Neo export."""
import json
import os
from pathlib import Path
import sys

import torch
from deepmd.calculator import DP
from evaluate import checksum
from run_gamma import benchmark

model,acceptance,spec,out=map(Path,sys.argv[1:])
accepted=json.loads(acceptance.read_text())
assert model.suffix==".pt2" and accepted["model_sha256"]==checksum(model) and accepted["passed"]
assert torch.cuda.device_count()==1 and torch.cuda.get_device_name()==accepted["gpu"]
assert os.environ["DP_TRITON_INFER"]=="2" and all(os.environ[k]=="0" for k in ("DP_TF32_INFER","DP_AMP_INFER"))
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
benchmark(DP(model=str(model.resolve())),spec,out,"DPA4-neo/"+accepted["model_sha256"])
