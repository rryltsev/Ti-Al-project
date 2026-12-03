"""Retrieve train and model-selection artifacts and verify both split evaluations."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
import tarfile


HERE=Path(__file__).resolve().parent
JOINT=HERE.parents[1]
sys.path.insert(0,str(JOINT/"dpa4_air"))
from run import checksum, ssh


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def download(stage, out=None):
    submit=json.loads((stage/"submission.json").read_bytes())
    jid,host=submit["job"],submit["host"]
    status=ssh(host,f"sacct -nPX -j {jid} -o JobIDRaw,State,Elapsed,ExitCode,NodeList").decode().strip()
    if status.split("|")[1]!="COMPLETED" or status.split("|")[3]!="0:0":
        raise ValueError(status)
    folder=submit["remote"]+"/job-"+jid
    cd="cd "+shlex.quote(folder)+" && "
    lines=ssh(host,cd+"test -s completed.txt && sha256sum -c --quiet results.sha256 && cat results.sha256")
    hashes={p:h for h,p in (row.split(None,1) for row in lines.decode().splitlines())}
    out=stage/"collected" if out is None else out
    out.mkdir(exist_ok=True)
    missing=[]
    for p,h in hashes.items():
        key=PurePosixPath(p)
        if key.is_absolute() or ".." in key.parts or "\\" in p:
            raise ValueError("Invalid result name")
        if not (out/p).is_file() or digest(out/p)!=h:
            missing.append(p)
    # Bound peak memory for the ten CPU-export packages.
    for i in range(0,len(missing),10):
        wanted=missing[i:i+10]
        blob=ssh(host,cd+"tar czf - "+" ".join(shlex.quote(p) for p in wanted))
        with tarfile.open(fileobj=io.BytesIO(blob),mode="r:gz") as tar:
            seen=set()
            for member in tar:
                if member.name not in wanted or member.name in seen or not member.isfile():
                    raise ValueError(member.name)
                raw=tar.extractfile(member).read()
                if checksum(raw)!=hashes[member.name]:
                    raise ValueError("Transfer failure "+member.name)
                dst=out/member.name
                dst.parent.mkdir(exist_ok=True,parents=True)
                dst.write_bytes(raw)
                seen.add(member.name)
            if seen!=set(wanted):
                raise ValueError("Incomplete tar")
    (out/"results.sha256").write_bytes(lines)
    completed=ssh(host,cd+"cat completed.txt").decode().strip()
    return out,dict(job=jid,remote=folder,slurm=status,completed=completed,files=hashes)


def collect_train():
    out,rec=download(HERE)
    cfg=json.loads((out/"input.json").read_bytes())
    summary=json.loads((out/"training_summary.json").read_bytes())
    old=json.loads((JOINT/"dpa4c_air/collected/input.json").read_bytes())
    for section in ("training_data","validation_data"):
        for val in (old,cfg):
            v=val["training"][section]
            v["systems"]=[Path(x).name for x in v["systems"]]
    old["training"].update(numb_steps=5000,max_ckpt_keep=10)
    if cfg!=old or sum(summary["optimizer_loss_masks"].values())!=5000 or summary["steps"]!=5000:
        raise ValueError("Recipe or optimizer count mismatch")
    ckpts={f"checkpoints/model.ckpt-{s}.pt" for s in range(500,5001,500)}
    if not ckpts.issubset(rec["files"]):
        raise ValueError("Missing checkpoint")
    rec["optimizer_loss_masks"]=summary["optimizer_loss_masks"]
    rec["original_checkpoint"]=json.loads((JOINT/"dpa4c_air/collected/results/pretrained-acceptance.json").read_bytes())["source_sha256"]
    (out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("verified checkpoints", len(ckpts), summary["optimizer_loss_masks"])


def collect_assessment():
    out,rec=download(HERE/"assessment/safe-basename", HERE/"assessment/collected")
    train=json.loads((HERE/"collected/receipt.json").read_bytes())
    selected=json.loads((out/"selection.json").read_bytes())
    old=JOINT/"dpa4c_air/collected/results"
    groups=selected["validation_groups"]
    if len(groups)!=11 or len(selected["scores"])!=11:
        raise ValueError("Incomplete validation manifest")
    for s in range(500,5001,500):
        d=out/f"step-{s}"
        source=(d/"source.sha256").read_text().split()[0]
        if source!=train["files"][f"checkpoints/model.ckpt-{s}.pt"]:
            raise ValueError(f"Training/evaluation checkpoint mismatch at step {s}")
        a=json.loads((d/"acceptance.json").read_bytes())
        hashes=selected["candidate_hashes"][str(s)]
        if not a["passed"] or a["job"]!=rec["job"] or a["freeze_triton_level"]!=2:
            raise ValueError(f"Missing export acceptance at {s}")
        if digest(d/"model.pt2")!=hashes["model_sha256"] or digest(d/"validation.jsonl")!=hashes["validation_predictions_sha256"]:
            raise ValueError(f"Physical candidate input changed at {s}")
    val=out/"metrics/metrics.csv"
    with val.open(encoding="utf8") as f:
        rows=[r for r in csv.DictReader(f) if r["dimension"]=="all"]
    candidate=min(rows,key=lambda row:(float(row["F_group_RMSE_eV_A"]),int(row["model"][4:])))
    best=selected["selected_step"]
    if len(rows)!=11 or int(candidate["model"][4:])!=best or any(int(row["frames"])!=51 for row in rows):
        raise ValueError("Selected model differs from full validation")
    archive=json.loads((JOINT/"dpa4c_air/collected/receipt.json").read_bytes())
    if digest(old/"pretrained-test.jsonl")!=archive["files"]["results/pretrained-test.jsonl"]:
        raise ValueError("Changed archived test baseline")
    subprocess.run([sys.executable,str(JOINT/"score_holdout.py"),str(JOINT/"data/test.extxyz"),str(HERE/"metrics/test"),
                    "--prediction","pretrained",str(old/"pretrained-test.jsonl"),
                    "--prediction",f"selected_step{best}",str(out/"selected-test.jsonl")],check=True)
    with (HERE/"metrics/test/metrics.csv").open(encoding="utf8") as f:
        diag=[r for r in csv.DictReader(f) if r["dimension"]=="all"]
    if len(diag)!=2 or any((r["frames"],r["groups"])!=("87","24") for r in diag):
        raise ValueError("Incomplete final test")
    selected_files={"frozen":str(out/f"step-{best}/model.pt2"),"native":str(out/f"step-{best}/native.pt"),
                    "optimizer_checkpoint":str(HERE/f"collected/checkpoints/model.ckpt-{best}.pt")} if best else {
                        "frozen":str(JOINT/"dpa4c_air/collected/pretrained.pt2")}
    rec.update(training_job=train["job"],selected_step=best,validation_scores=selected["scores"],
               test=diag,selected_files={label:{"path":Path(p).relative_to(JOINT).as_posix(),"sha256":digest(Path(p))}
                                          for label,p in selected_files.items()})
    (out/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("selected",best,"validation",selected["scores"],"test",diag)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("train","assessment"))
    action=p.parse_args().action
    if action=="train":
        collect_train()
    else:
        collect_assessment()
