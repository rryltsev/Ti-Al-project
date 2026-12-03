"""Stage the fresh 5000-step training run without test inputs and archive its ten checkpoints."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shlex
import sys
import time

HERE=Path(__file__).resolve().parent
JOINT=HERE.parents[1]
sys.path.insert(0,str(JOINT/"dpa4_air"))
import run as shared


def wait(record,validation=False):
    sub=json.loads((record/"submission.json").read_bytes())
    job=sub["job"]
    directory=sub["remote"]+("/persist" if validation else "/job-"+job)
    previous=None
    while True:
        info=("find . -mindepth 2 -maxdepth 2 -name accepted.sha256 | sort | tail -1" if validation
              else "ls -1 milestones 2>/dev/null | tail -1")
        blob=shared.ssh(sub["host"],f"sacct -nPX -j {job} -o JobIDRaw,State,ExitCode; "
            f"if test -d {shlex.quote(directory)}; then cd {shlex.quote(directory)}; {info}; fi").decode().splitlines()
        status=next(x for x in blob if x.startswith(job+"|")).split("|")[1]
        msg=" ".join(blob)
        if msg!=previous:
            line=datetime.now().astimezone().isoformat(timespec="seconds")+" "+msg
            with (record/"progress.log").open("a") as out:
                out.write(line+"\n")
            print(line,flush=True)
            previous=msg
        if status=="COMPLETED":
            return
        if status not in {"PENDING","CONFIGURING","RUNNING","COMPLETING"}:
            raise RuntimeError(blob)
        time.sleep(55)


def payload():
    data=JOINT/"data"
    manifest=json.loads((data/"summary.json").read_bytes())["file_sha256"]
    files={}
    for split in ("train","validation"):
        p=data/(split+".extxyz")
        files["data/"+p.name]=p.read_bytes()
        assert shared.checksum(files["data/"+p.name])==manifest[p.name]
    for p in (HERE/"train.py",HERE/"job.sbatch",JOINT/"dpa4_air/prepare_joint.py",
              JOINT/"dpa4_air/runtime.sh",JOINT.parent/"dpa4/neo_input.json",JOINT.parent/"dpa4/evaluate.py"):
        files[p.name]=p.read_bytes()
    return files


def collect():
    sub=json.loads((HERE/"submission.json").read_bytes())
    job=sub["job"]
    work=sub["remote"]+"/job-"+job
    slurm=shared.ssh(sub["host"],f"sacct -nPX -j {job} -o JobIDRaw,State,ExitCode").decode().splitlines()
    assert f"{job}|COMPLETED|0:0" in slurm
    pref="cd "+shlex.quote(work)+" && "
    actual=shared.ssh(sub["host"],pref+"test -s completed.txt && sha256sum --quiet -c results.sha256 && cat results.sha256")
    hashes={n:d for d,n in (r.split(None,1) for r in actual.decode().splitlines())}
    assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in hashes)
    for step in range(500,5001,500):
        assert f"checkpoints/model.ckpt-{step}.pt" in hashes
        assert all(f"milestones/{step:04d}/{n}" in hashes for n in ("merged.pt","adapter.pt","reference.json","native-equivalence.json","milestone.json"))
    out=HERE/"collected"
    for name,digest in hashes.items():
        dest=out/name
        if dest.is_file() and shared.checksum(dest.read_bytes())==digest:
            continue
        blob=shared.ssh(sub["host"],pref+"cat "+shlex.quote(name))
        assert shared.checksum(blob)==digest
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(blob)
    for step in range(500,5001,500):
        p=out/f"milestones/{step:04d}"
        proof=json.loads((p/"milestone.json").read_bytes())
        assert proof["steps"]==step and proof["optimizer_state_entries"] and proof["fresh_optimizer"] and proof["frozen_changed"]==0
        assert proof["raw_sha256"]==hashes[f"checkpoints/model.ckpt-{step}.pt"] and proof["merged_sha256"]==hashes[f"milestones/{step:04d}/merged.pt"]
        assert json.loads((p/"native-equivalence.json").read_bytes())["passed"]
    (out/"receipt.json").write_text(json.dumps(dict(job=job,workdir=work,slurm=slurm,files=hashes),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("submit","inspect","collect"))
    p.add_argument("--account",choices=("u2626",),default="u2626")
    p.add_argument("--host",default="umt-u2626")
    p.add_argument("--remote",default="/misc/home6/u2626/tialzr-joint-v2-lora16-5000-20261203-01")
    p.add_argument("--when-complete",action="store_true")
    args=p.parse_args()
    if args.action=="submit":
        shared.dispatch(args,HERE,payload())
    elif args.action=="collect":
        if args.when_complete:
            wait(HERE)
        collect()
    else:
        print(json.dumps({n:shared.checksum(b) for n,b in payload().items()},indent=2))
