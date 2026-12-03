"""Validate native CPU, native GPU and frozen GPU, then lock the validation-only decision."""
import argparse
import json
import os
from pathlib import Path
import platform
from importlib.metadata import version

import numpy as np
import torch
from ase.io import iread
from deepmd.calculator import DP

from evaluate import checksum, geometry_probes, prediction
from score_holdout import measure, references, summarize

ROOT=Path(os.environ["SLURM_SUBMIT_DIR"])
TRAIN=ROOT/"data/train.extxyz"
LIMITS=dict(energy_eV_per_atom=1e-5,force_max_eV_per_A=2e-4,stress_max_eV_per_A3=1e-6)


def put(path, data):
    path=Path(path)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def compare(new,ref,n):
    assert new["id"]==ref["id"]
    vals=[abs(new["e"]-ref["e"])/n,np.max(abs(np.array(new["f"])-ref["f"])),
          np.max(abs(np.array(new["s"])-ref["s"]))]
    return {k:float(x) for k,x in zip(LIMITS,vals)}


def probe(model,ref):
    frames=list(iread(TRAIN,format="extxyz"))
    by_id={a.info["config_id"]:a for a in [*frames,*geometry_probes(TRAIN)]}
    out=[]
    for row in ref["rows"]:
        a=by_id[row["id"]]
        e,f,s=prediction(model,a)
        out.append(dict(id=row["id"],e=e,f=f.tolist(),s=s.tolist(),n=len(a)))
    return out


def validate(action,model_path):
    assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name()
    src=Path(json.loads((ROOT/"export-source.json").read_bytes())["merged"])
    cpu=json.loads((ROOT/"merged-reference.json").read_bytes())
    assert cpu["source_sha256"]==checksum(src) and cpu["train_sha256"]==checksum(TRAIN)
    rows=probe(DP(model=str(model_path.resolve())),cpu)
    checks=[]
    refs={"vs_cpu_source":cpu}
    if action=="accept":
        refs["vs_gpu_source"]=json.loads(Path("results/finetuned-reference.json").read_bytes())
    for i,r in enumerate(rows):
        checks.append(dict(id=r["id"],**{k:compare(r,v["rows"][i],r["n"]) for k,v in refs.items()}))
    passed=all(all(value<=LIMITS[k] for k,value in diff.items()) for row in checks
               for name,diff in row.items() if name!="id")
    common=dict(model=str(model_path.resolve()),source=str(src),source_sha256=checksum(src),
                geometry_file_sha256=checksum(TRAIN),gpu=torch.cuda.get_device_name(),host=platform.node(),
                job=os.environ["SLURM_JOB_ID"],passed=passed,checks=checks,limits=LIMITS,
                versions={k:version(k) for k in ("deepmd-kit","torch","ase")},
                flags={k:os.environ[k] for k in ("DP_TRITON_INFER","DP_TF32_INFER","DP_AMP_INFER","DP_COMPILE_INFER")})
    if action=="native":
        assert os.environ["DP_TRITON_INFER"]=="0" and model_path.suffix==".pt"
        put("results/finetuned-reference.json",dict(**common,rows=rows,sha256=checksum(src)))
    else:
        assert os.environ["DP_TRITON_INFER"]=="2" and model_path.suffix==".pt2"
        put("results/finetuned-acceptance.json",dict(**common,rows=checks,freeze_triton_level=2,
                                                    model_sha256=checksum(model_path),target_device="cuda"))
    if not passed:
        raise ValueError("E/F/stress equivalence failed; see recorded checks.")


def lock():
    refs=references(ROOT/"data/validation.extxyz")
    hashes=json.loads((ROOT/"baselines.json").read_bytes())
    scores={}
    val_hashes={}
    for candidate in ("pretrained","full_finetuned","lora16"):
        p=Path("results/finetuned-validation.jsonl") if candidate=="lora16" else ROOT/(candidate+"-validation.jsonl")
        val_hashes[candidate]=checksum(p)
        if candidate!="lora16":
            assert val_hashes[candidate]==hashes[candidate]["prediction_sha256"]
        rows=[json.loads(line) for line in p.read_text().splitlines()]
        assert len(rows)==len(refs) and {r["config_id"] for r in rows}==refs.keys()
        scores[candidate]=summarize([measure(refs[r["config_id"]],r) for r in rows])["F_group_RMSE_eV_A"]
    selected=min(scores,key=scores.get)
    digests={k:v["model_sha256"] for k,v in hashes.items()}
    digests["lora16"]=json.loads(Path("results/finetuned-acceptance.json").read_bytes())["model_sha256"]
    put("results/selection.json",dict(selected=selected,scores=scores,candidate_sha256=digests,
        evaluated_candidate="lora16",validation_sha256=checksum(ROOT/"data/validation.extxyz"),
        prediction_sha256=val_hashes,criterion="Group-balanced force component RMSE on 51 frozen validation frames.",
        tie_order=list(scores)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("native","accept","lock"))
    parser.add_argument("model",nargs="?",type=Path)
    args=parser.parse_args()
    if args.action=="lock":
        lock()
    else:
        validate(args.action,args.model)
