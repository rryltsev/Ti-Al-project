"""Print the last complete, native and optimizer-bearing LoRA checkpoint in one predecessor."""
from pathlib import Path
import re
import sys

import torch

base=Path(sys.argv[1]).resolve()
candidates=[]
for x in (base/"checkpoints").glob("model.ckpt-*.pt"):
    match=re.fullmatch(r"model\.ckpt-(\d+)\.pt",x.name)
    if match:
        candidates.append((int(match[1]),x))
for step,p in sorted(candidates,reverse=True):
    ckpt=torch.load(p,map_location="cpu",weights_only=True)
    assert ckpt["optimizer"]["state"]
    assert int(ckpt["model"]["_extra_state"]["train_infos"]["step"])+1==step
    assert any("B_by_l" in n for n in ckpt["model"])
    assert (base/"parameters.json").is_file()
    print(p)
    break
