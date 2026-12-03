"""Train the installed native SeZM LoRA adapter and audit the actual optimization mask."""
from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from copy import deepcopy

import numpy as np
import torch
from ase.io import iread
from deepmd.calculator import DP
from deepmd.main import main
from deepmd.pt.loss.ener import EnergyStdLoss
from deepmd.pt.model.descriptor.sezm_nn.lora import LoRASO2, LoRASO3
from deepmd.pt.train.training import Trainer

from evaluate import checksum, geometry_probes, prediction

ROOT=Path(os.environ["SLURM_SUBMIT_DIR"])
TRAIN=ROOT/"data/train.extxyz"
SOURCE=Path(os.environ.get("LORA_BASE",sys.argv[-1])).resolve()
SOURCE_SHA="7ac5fb696fc057229ceebc33f31f7a96b2f3616ac5b63a512acd1848f2d41a09"
assert checksum(SOURCE)==SOURCE_SHA
wrapper=torch.load(SOURCE,map_location="cpu",weights_only=True)
state=wrapper.get("model",wrapper)
restart_file=os.environ.get("LORA_RESTART")
resume=None
resume_step=0
if restart_file:
    resume=torch.load(restart_file,map_location="cpu",weights_only=True)
    resume_step=int(resume["model"]["_extra_state"]["train_infos"]["step"])+1
    assert 0<resume_step<1000 and resume["optimizer"]["state"]
    # This installed Trainer loads dense state before injecting LoRA. Preserve the
    # trained dense subspace; restore A/B after native injection and restore moments natively.
    plain={k:v for k,v in resume["model"].items() if k in state}
    plain["_extra_state"]=deepcopy(plain["_extra_state"])
    plain["_extra_state"]["model_params"].pop("lora",None)
    # Backend stores the zero-based last completed index; range(start_step,...) needs the next index.
    plain["_extra_state"]["train_infos"]["step"]=resume_step
    torch.save({"model":plain,"optimizer":resume["optimizer"]},"initialization.pt")
    sys.argv[sys.argv.index("--init-model")]="--restart"
else:
    torch.save(state,"initialization.pt")
sys.argv[-1]=str(Path("initialization.pt").resolve())

doc=json.loads(Path("input.json").read_bytes())
doc["model"]["lora"]={"rank":16,"alpha":16}
if os.environ.get("LORA_SAVE_FREQ"):
    doc["training"]["save_freq"]=int(os.environ["LORA_SAVE_FREQ"])
Path("input.json").write_text(json.dumps(doc,indent=2)+"\n")
torch.manual_seed(20261203)
init_fn=Trainer.__init__
save_fn=Trainer.save_model
loss_fn=EnergyStdLoss.forward
signature=inspect.signature(loss_fn)
observed=Counter()
inventory={}
limits=np.array([1e-5,2e-4,1e-6])


def write(path, data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def role(name):
    for part in name.split("."):
        if part in ("A_by_l","A_m0","A_m"):
            return "A"
        if part in ("B_by_l","B_m0","B_m"):
            return "B"
    return "base"


def live(model, atoms):
    previous=model.training
    model.eval()
    try:
        device=next(model.parameters()).device
        cell=torch.as_tensor(np.array(atoms.cell).reshape(1,9),dtype=torch.float64,device=device)
        pos=torch.as_tensor(atoms.positions.reshape(1,-1,3),dtype=torch.float64,device=device)
        types=torch.tensor([[model.get_type_map().index(el) for el in atoms.get_chemical_symbols()]],
                           dtype=torch.int64,device=device)
        with torch.enable_grad():
            result=model(coord=pos,atype=types,box=cell)
        e=float(result["energy"].detach().cpu().reshape(-1)[0])
        f=result["force"].detach().cpu().numpy().reshape(-1,3)
        v=result["virial"].detach().cpu().numpy().reshape(3,3)
        s=-(v+v.T)/(2*atoms.get_volume())
        return e,f,s.flat[[0,4,8,5,2,1]]
    finally:
        model.train(previous)


def probes():
    frames=list(iread(TRAIN,format="extxyz"))
    selected={a.info["config_id"]:a for a in geometry_probes(TRAIN)}
    for domain in sorted({a.info["domain"] for a in frames}):
        a=min((f for f in frames if f.info["domain"]==domain),key=len)
        selected[a.info["config_id"]]=a
    return list(selected.values())


def equivalence(model, merged, name, initial=False):
    dense=DP(model=str(Path(merged).resolve()))
    starting=DP(model=str(SOURCE)) if initial else None
    checks=[]
    references=[]
    for a in probes():
        v=live(model,a)
        m=prediction(dense,a)
        pairs={"live_vs_merged":(v,m)}
        if starting is not None:
            pairs["live_vs_pretrained"]=(v,prediction(starting,a))
        row={"config_id":a.info["config_id"]}
        for k,(x,y) in pairs.items():
            err=np.array([abs(x[0]-y[0])/len(a),np.max(abs(x[1]-y[1])),np.max(abs(x[2]-y[2]))])
            row[k]=err.tolist()
            if not np.isfinite(err).all() or np.any(err>limits):
                raise ValueError((name,a.info["config_id"],k,err))
        checks.append(row)
        references.append(dict(id=a.info["config_id"],e=float(m[0]),f=m[1].tolist(),s=m[2].tolist()))
    write(name+".json",dict(passed=True,limits=limits.tolist(),checks=checks))
    if name=="final-equivalence" or (name=="restart-equivalence" and os.environ.get("LORA_GPU_HANDOFF")):
        dest="merged-reference.json" if name=="final-equivalence" else "restart-gpu-reference.json"
        write(dest,dict(rows=references,source_sha256=checksum(Path(merged)),
                                           train_sha256=checksum(TRAIN)))


def init(trainer,*args,**kwargs):
    init_fn(trainer,*args,**kwargs)
    assert trainer._lora_enabled and trainer.num_steps==1000 and trainer.start_step==resume_step
    assert bool(trainer.restart_training)==bool(restart_file)
    modules={n:m for n,m in trainer.wrapper.named_modules() if isinstance(m,(LoRASO2,LoRASO3))}
    assert modules and all(m.rank==16 and m.scaling==1 for m in modules.values())
    trainables=Counter()
    params=dict(trainer.wrapper.named_parameters())
    if resume is not None:
        old=json.loads((Path(restart_file).parent.parent/"parameters.json").read_bytes())
        inventory.update(old["parameters"])
        assert inventory.keys()==params.keys()
        with torch.no_grad():
            for n,p in params.items():
                assert n in resume["model"] and list(p.shape)==inventory[n]["shape"]
                assert p.requires_grad==inventory[n]["trainable"]
                if role(n)!="base":
                    p.copy_(resume["model"][n].to(device=p.device,dtype=p.dtype))
                assert torch.equal(p.detach().cpu(),resume["model"][n])
                if not p.requires_grad:
                    assert tensor_hash(p)==inventory[n]["initial_sha256"]
        current=trainer.optimizer.state_dict()
        saved=resume["optimizer"]
        assert current["state"].keys()==saved["state"].keys()
        assert current["param_groups"]==saved["param_groups"]
        n_tensors=0
        for key,values in saved["state"].items():
            assert values.keys()==current["state"][key].keys()
            for sub,v in values.items():
                cv=current["state"][key][sub]
                if isinstance(v,torch.Tensor):
                    assert torch.equal(v.cpu(),cv.cpu()),(key,sub)
                    n_tensors+=1
                else:
                    assert v==cv
        assert n_tensors
        write("parameters.json",old)
        trainer.save_model_merged(Path("restart-merged.pt"),step=resume_step-1)
        equivalence(trainer.wrapper.model["Default"],"restart-merged.pt","restart-equivalence")
        # Native training checkpoints have no iterator state. Advance the deterministic
        # data streams under the same seed and order, without repeating gradient updates.
        for step in range(1,resume_step+1):
            trainer._next_training_batch("Default")
            if step==1 or step%trainer.disp_freq==0:
                for _ in range(trainer.valid_numb_batch):
                    trainer.get_data(is_train=False,task_key="Default")
        write("restart-details.json",dict(checkpoint=restart_file,sha256=checksum(Path(restart_file)),
              completed_updates=resume_step,next_loop_index=trainer.start_step,
              restored_parameter_tensors=len(params),restored_optimizer_tensors=n_tensors,
              replayed_training_batches=resume_step,old_data_iterator_serialized=False))
        if os.environ.get("LORA_GPU_HANDOFF"):
            assert next(trainer.wrapper.parameters()).is_cuda and "A100" in torch.cuda.get_device_name()
            cpu_env={**os.environ,"DEVICE":"cpu","CUDA_VISIBLE_DEVICES":"","DP_TRITON_INFER":"0","DP_CUDA_INFER":"0"}
            subprocess.run([sys.executable,str(ROOT/"cpu_reference.py"),"restart-merged.pt",
                            "restart-gpu-reference.json","restart-cpu-reference.json"],env=cpu_env,check=True)
            ready=dict(step=resume_step,checkpoint_sha256=checksum(Path(restart_file)),
                       gpu=torch.cuda.get_device_name(),job=os.environ["SLURM_JOB_ID"],updates_since_restore=0)
            write("gpu-handoff-ready.json",ready)
            release=Path("continue-authorized.json")
            for _ in range(180):
                if release.is_file():
                    assert json.loads(release.read_bytes())==ready
                    break
                time.sleep(5)
            else:
                raise RuntimeError("No confirmed handoff, stopping before any GPU training updates")
        return
    for n,p in params.items():
        kind=role(n)
        if kind=="base":
            assert n in state and torch.equal(state[n],p.detach().cpu()),n
            bucket="trainable_base" if p.requires_grad else "frozen_base"
        else:
            assert n not in state and p.requires_grad
            assert p.shape[-2 if kind=="A" else -1]==16,n
            if kind=="B":
                assert torch.count_nonzero(p)==0
            bucket="adapter_"+kind
        trainables[bucket]+=p.numel()
        inventory[n]=dict(role=bucket,shape=list(p.shape),numel=p.numel(),trainable=p.requires_grad,
                          initial_sha256=tensor_hash(p))
    assert set(trainables)=={"trainable_base","frozen_base","adapter_A","adapter_B"}
    migrations={}
    for n,b in trainer.wrapper.named_buffers():
        if n in state and not torch.equal(b.detach().cpu(),state[n]):
            if n!="model.Default.atomic_model.descriptor.version_tensor":
                raise ValueError("Unexpected starting buffer change: "+n)
            migrations[n]=[state[n].item(),b.item()]
            assert 1.1<=migrations[n][0]<1.2 and np.isclose(migrations[n][1],1.2)
    write("parameters.json",dict(parameters=inventory,counts=dict(trainables),
          modules={n:{"class":type(m).__name__,"rank":m.rank,"alpha_over_rank":m.scaling} for n,m in modules.items()},
          starting_buffer_migrations=migrations,backend=inspect.getfile(Trainer),backend_sha256=checksum(Path(inspect.getfile(Trainer))),
          optimizer=type(trainer.optimizer).__name__,device=str(next(trainer.wrapper.parameters()).device)))
    trainer.save_model_merged(Path("initial-merged.pt"))
    equivalence(trainer.wrapper.model["Default"],"initial-merged.pt","initial-equivalence",True)


def loss(self,*args,**kwargs):
    labels=signature.bind(self,*args,**kwargs).arguments["label"]
    flags=tuple(float(torch.as_tensor(labels["find_"+s]).reshape(-1)[0]) for s in ("energy","force","virial"))
    assert flags in ((0.,1.,0.),(1.,1.,1.))
    observed["F" if flags[0]==0 else "EFS"]+=1
    return loss_fn(self,*args,**kwargs)


def save(trainer, save_path, lr=0., step=0, **kwargs):
    save_fn(trainer, save_path,lr=lr,step=step,**kwargs)
    if step+1!=trainer.num_steps or Path("training-summary.json").exists():
        return
    changes=Counter()
    snapshot={}
    changed_names=[]
    for n,p in trainer.wrapper.named_parameters():
        rec=inventory[n]
        assert bool(p.requires_grad)==rec["trainable"]
        key=tensor_hash(p)
        if key!=rec["initial_sha256"]:
            if not rec["trainable"] or not torch.isfinite(p).all():
                raise ValueError("Changed frozen or nonfinite tensor: "+n)
            changes[rec["role"]]+=p.numel()
            changed_names.append(n)
        if rec["trainable"]:
            snapshot[n]=p.detach().cpu().clone()
    assert changes["adapter_A"] and changes["adapter_B"] and set(observed)=={"F","EFS"}
    raw=torch.load(save_path,map_location="cpu",weights_only=True)
    opt=raw.get("optimizer")
    assert isinstance(opt,dict) and opt.get("state"), list(raw)
    for n,p in snapshot.items():
        assert torch.equal(p,raw["model"][n])
    torch.save(dict(base_sha256=SOURCE_SHA,rank=16,alpha=16,step=step+1,trainable_state=snapshot),"adapter.pt")
    trainer.save_model_merged(Path("adapted.pt"),lr=lr,step=step)
    equivalence(trainer.wrapper.model["Default"],"adapted.pt","final-equivalence")
    write("training-summary.json",dict(steps=step+1,seed=20261203,lr=float(lr),rank=16,alpha=16,
          source_sha256=SOURCE_SHA,host=platform.node(),device=str(next(trainer.wrapper.parameters()).device),
          resumed_from_step=resume_step,
          native_optimizer_checkpoint=str(save_path),optimizer_state_entries=len(opt["state"]),
          changed_parameters=changed_names,changed_numel_by_role=dict(changes),frozen_changed=0,
          loss_calls_including_validation=dict(observed),adapter_sha256=checksum(Path("adapter.pt")),
          merged_sha256=checksum(Path("adapted.pt"))))


Trainer.__init__=init
Trainer.save_model=save
EnergyStdLoss.forward=loss
main()
