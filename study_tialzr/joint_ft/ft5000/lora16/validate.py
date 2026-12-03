"""Accept each frozen candidate against its native reference, then lock the validation winner."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from zipfile import ZipFile

import numpy as np
import torch
from ase.io import iread
from deepmd.calculator import DP
from evaluate import checksum,geometry_probes,prediction
from score_holdout import measure,references,summarize

ROOT=Path(os.environ["SLURM_SUBMIT_DIR"])
TRAIN=ROOT/"data/train.extxyz"
VALIDATION=ROOT/"data/validation.extxyz"
LIMITS=dict(energy_eV_per_atom=1e-5,force_max_eV_per_A=2e-4,stress_max_eV_per_A3=1e-6)


def put(path,obj):
    path=Path(path)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def probe(step,model_path,native):
    source=Path((ROOT/"training-workdir.txt").read_text().strip())/f"milestones/{step:04d}"
    state=json.loads((source/"milestone.json").read_bytes())
    assert state["steps"]==step and state["frozen_changed"]==0 and state["fresh_optimizer"]
    assert state["merged_sha256"]==checksum(source/"merged.pt")
    assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name()
    assert os.environ["DP_TRITON_INFER"]==("0" if native else "2")
    if native:
        assert model_path.resolve()==(source/"merged.pt").resolve()
        ref=json.loads((source/"reference.json").read_bytes())
        assert ref["train_sha256"]==checksum(TRAIN) and ref["source_sha256"]==state["merged_sha256"]
        assert json.loads((source/"native-equivalence.json").read_bytes())["passed"]
    else:
        assert model_path.name=="adapted.pt2"
        with ZipFile(model_path) as archive:
            contents=archive.namelist()
            assert "model/extra/metadata.json" in contents
            assert any(n.startswith("adapted/data/aotinductor/model/") and n.endswith(".wrapper.so") for n in contents)
        ref=json.loads(Path("runtime-reference.json").read_bytes())
        assert ref["passed"] and ref["source_sha256"]==state["merged_sha256"] and ref["geometry_file_sha256"]==checksum(TRAIN)
    atoms={a.info["config_id"]:a for a in [*iread(TRAIN,format="extxyz"),*geometry_probes(TRAIN)]}
    calc=DP(model=str(model_path.resolve()))
    rows=[]
    checks=[]
    for row in ref["rows"]:
        a=atoms[row["id"]]
        e,f,s=prediction(calc,a)
        ds=[abs(e-row["e"])/len(a),float(np.abs(f-row["f"]).max()),float(np.abs(s-row["s"]).max())]
        checks.append(dict(id=row["id"],errors=dict(zip(LIMITS,ds))))
        rows.append(dict(id=row["id"],e=e,f=f.tolist(),s=s.tolist()))
    assert len(rows)==8
    passed=all(np.isfinite(v) and v<=LIMITS[k] for row in checks for k,v in row["errors"].items())
    out=dict(passed=bool(passed),model=str(model_path.resolve()),model_sha256=checksum(model_path),
             source=str((source/"merged.pt").resolve()),source_sha256=state["merged_sha256"],geometry_file_sha256=checksum(TRAIN),
             gpu=torch.cuda.get_device_name(),host=platform.node(),job=os.environ["SLURM_JOB_ID"],step=step,limits=LIMITS,
             versions={k:version(k) for k in ("deepmd-kit","torch","ase")},checks=checks)
    if native:
        put("runtime-reference.json",dict(**out,rows=rows))
    else:
        put("acceptance.json",dict(**out,freeze_triton_level=2,rows=checks))
    assert passed,(step,checks)


def lock():
    refs=references(VALIDATION)
    assert len(refs)==51
    scores=[]
    for step in range(0,5001,500):
        point=Path(f"{step:04d}")
        if step:
            accept=json.loads((point/"acceptance.json").read_bytes())
            predictions=point/"validation.jsonl"
            assert accept["passed"] and accept["model_sha256"]==checksum(point/"adapted.pt2") and accept["step"]==step
        else:
            accept=json.loads((ROOT/"original-acceptance.json").read_bytes())
            predictions=ROOT/"original-validation.jsonl"
            assert accept["passed"] and accept["source_sha256"]=="7ac5fb696fc057229ceebc33f31f7a96b2f3616ac5b63a512acd1848f2d41a09"
        lines=[json.loads(l) for l in predictions.read_text().splitlines()]
        assert len(lines)==len(refs) and {r["config_id"] for r in lines}==refs.keys()
        metrics=summarize([measure(refs[r["config_id"]],r) for r in lines])
        scores.append(dict(step=step,model_sha256=accept["model_sha256"],source_sha256=accept["source_sha256"],
                           predictions_sha256=checksum(predictions),F_group_RMSE_eV_A=metrics["F_group_RMSE_eV_A"]))
    winner=min(scores,key=lambda r:(r["F_group_RMSE_eV_A"],r["step"]))
    put("selection.json",dict(selected=winner["step"],winner=winner,candidates=scores,
        validation_sha256=checksum(VALIDATION),n_validation=len(refs),criterion="Group-balanced Cartesian F RMSE, then earliest step."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("native","accept","lock"))
    p.add_argument("step",nargs="?",type=int)
    p.add_argument("model",nargs="?",type=Path)
    a=p.parse_args()
    if a.action=="lock":
        lock()
    else:
        probe(a.step,a.model,a.action=="native")
