"""Independently inspect the saved adapter, untouched tensors, and native optimizer."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

import torch
from ase.io import iread
from ase.neighborlist import neighbor_list


def sha(path):
    with path.open("rb") as infile:
        return file_digest(infile,"sha256").hexdigest()


def state(path):
    return torch.load(path,map_location="cpu",weights_only=True)


base_file,work=map(Path,sys.argv[1:])
summary=json.loads((work/"training-summary.json").read_bytes())
inventory=json.loads((work/"parameters.json").read_bytes())
baseline=state(base_file)
baseline=baseline.get("model",baseline)
raw=state(work/"checkpoints/model.ckpt-1000.pt")
saved=raw["model"]
adapter=state(work/"adapter.pt")
assert sha(base_file)==summary["source_sha256"]==adapter["base_sha256"]
assert sha(work/"adapter.pt")==summary["adapter_sha256"]
assert sha(work/"adapted.pt")==summary["merged_sha256"]
assert adapter["step"]==1000==int(saved["_extra_state"]["train_infos"]["step"])+1
assert raw["optimizer"]["state"] and raw["optimizer"]["param_groups"]
params=inventory["parameters"]
trainable=[k for k,v in params.items() if v["trainable"]]
frozen=[k for k,v in params.items() if not v["trainable"]]
assert set(adapter["trainable_state"])==set(trainable)
for name in trainable:
    assert torch.equal(adapter["trainable_state"][name],saved[name]),name
for name in frozen:
    assert baseline[name].dtype==saved[name].dtype and torch.equal(baseline[name],saved[name]),name

base_buffers={k for k,v in baseline.items() if isinstance(v,torch.Tensor) and k not in params}
saved_buffers={k for k,v in saved.items() if isinstance(v,torch.Tensor) and k not in params}
assert base_buffers<=saved_buffers
changed_buffers={}
for name in sorted(base_buffers):
    if baseline[name].dtype==saved[name].dtype and torch.equal(baseline[name],saved[name]):
        continue
    assert saved[name].numel()==baseline[name].numel()==1,name
    actual=[baseline[name].item(),saved[name].item()]
    if name=="model.Default.min_nbor_dist":
        distances=[]
        for a in iread(work.parent/"data/train.extxyz",format="extxyz"):
            neighbors=neighbor_list("d",a,4.0)
            if len(neighbors):
                distances.append((float(neighbors.min()),a.info["config_id"]))
        minimum,cid=min(distances)
        assert actual[0]==-1 and abs(actual[1]-minimum)<1e-7,(actual,minimum)
        changed_buffers[name]=dict(values=actual,computed_train_nearest_distance_A=minimum,config_id=cid)
    else:
        assert name in inventory["starting_buffer_migrations"] and actual==inventory["starting_buffer_migrations"][name],name
        changed_buffers[name]=dict(values=actual)
proof=dict(source_sha256=summary["source_sha256"],adapter_sha256=summary["adapter_sha256"],
           raw_checkpoint_sha256=sha(work/"checkpoints/model.ckpt-1000.pt"),steps=adapter["step"],
           optimizer_state_entries=len(raw["optimizer"]["state"]),optimizer_groups=len(raw["optimizer"]["param_groups"]),
           verified_trainable_tensors=len(trainable),verified_frozen_tensors=len(frozen),
           verified_frozen_numel=sum(params[k]["numel"] for k in frozen),
           base_buffer_count=len(base_buffers),base_buffer_migrations=changed_buffers,
           new_saved_buffer_names=sorted(saved_buffers-base_buffers))
print(json.dumps(proof,indent=2))
