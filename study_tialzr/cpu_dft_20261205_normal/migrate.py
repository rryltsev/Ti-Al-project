"""Upgrade only unstarted Ti-Al-Zr CPU SPEs, and transfer exact GPU duplicates."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time

from validate import poscar_header

HERE = Path(__file__).resolve().parent
HOME = Path("/misc/home6/u2626")
BASE = HOME/"sacred_anchor_dataset"
ROOT = BASE/"dft_pipline_stage/dft_calculations_fast"
RECOVERY = BASE/"logs/tialzr_recovery_20261202"
DISPATCH_LOG = BASE/"logs/batcher_fast/dft_batcher_fast.log"
RECEIPTS = HERE/"migration"
OUTPUTS = ("OUTCAR","vasprun.xml","OSZICAR","STOPCAR","vaspout.h5","WAVECAR","CHGCAR")
ENV = {k:v for k,v in os.environ.items() if not k.startswith("SBATCH_")}


def run(*args, cwd=None):
    return subprocess.check_output(args,env=ENV,cwd=cwd,text=True,stderr=subprocess.STDOUT,timeout=30).strip()


def write(path,content):
    new = path.with_name(f".{path.name}.{os.getpid()}.next")
    new.write_bytes(content)
    if path.exists():
        new.chmod(stat.S_IMODE(path.stat().st_mode))
    os.replace(new,path)


def save(path,obj):
    write(path,(json.dumps(obj,indent=2,sort_keys=True)+"\n").encode())


def read(path):
    return path.read_text().strip() if path.is_file() else ""


def gpu_rows():
    result={}
    for tag,job in (("normal60","21050606"),("followup","21052311")):
        root=HOME/("tialzr-gpu-dft-20261205-"+tag+"-01")
        receipt=json.loads(read(root/"submission.01.receipt.json"))
        manifest=root/"manifest.json"
        assert receipt["job_id"]==job and receipt["hashes"]["manifest.json"]==hashlib.sha256(manifest.read_bytes()).hexdigest()
        for row in json.loads(read(manifest))["rows"]:
            if row.get("reference"):
                result[Path(row["reference"]).relative_to(ROOT).as_posix()]=None
            if row.get("source"):
                result[row["source"]]=(job,root/"cases"/row["id"],row)
    return result


def queue():
    found=defaultdict(list)
    for l in run("squeue","-h","-u","u2626","-o","%i|%T|%P|%Z").splitlines():
        j,s,p,w=l.split("|",3)
        found[Path(w).resolve()].append((j,s,p))
    return found


def relative(path):
    return path.relative_to(ROOT).as_posix()


def pending_fields(job,path):
    f=dict(re.findall(r"(?:^| )([A-Za-z][A-Za-z0-9:/]*)=(\S+)",run("scontrol","show","job","-o",job)))
    assert (f["JobId"],f["UserId"].split("(")[0],f["Partition"],Path(f["WorkDir"]).resolve(),
            f["Command"],f["JobState"],f["Restarts"])==(job,"u2626","apollo",path,str(path/"run_vasp.sh"),"PENDING","0")
    return f


def gate(job,path):
    fields=pending_fields(job,path)
    assert fields["Reason"] in ("Resources","Priority","None") and int(fields["Priority"])>0
    assert read(path/".status")==f"PENDING {job}"
    stamp=(datetime.now()+timedelta(minutes=30)).replace(microsecond=0).isoformat()
    run("scontrol","update","JobId="+job,"StartTime="+stamp)
    assert pending_fields(job,path)["EligibleTime"]==stamp
    return fields,stamp


def cancel(job,path,stamp):
    assert pending_fields(job,path)["EligibleTime"]==stamp
    assert datetime.fromisoformat(stamp)-datetime.now()>timedelta(minutes=5)
    run("scancel","--state=PENDING","--partition=apollo","--user=u2626",job)
    for _ in range(12):
        data=run("sacct","-nPX","-j",job,"-o","JobIDRaw,State%40,ElapsedRaw,NodeList%90,WorkDir%500").split("|")
        if (len(data)==5 and data[0]==job and data[1].startswith("CANCELLED") and data[2]=="0"
                and data[3] in ("","None assigned","(null)") and Path(data[4]).resolve()==path):
            return
        time.sleep(2)
    raise RuntimeError("Cancellation awaits Slurm accounting reconciliation: "+job)


def require_pristine(path):
    assert not any((path/f).exists() for f in OUTPUTS)
    assert not any((path/"vaspout").glob("*.h5"))


def prepare(path):
    info=RECEIPTS/relative(path)
    info.mkdir(parents=True,exist_ok=True)
    require_pristine(path)
    old=(path/"INCAR").read_bytes()
    new,count=re.subn(rb"(?im)^([ \t]*ALGO[ \t]*=[ \t]*)(?:Fast|Normal)\b",rb"\g<1>Normal",old)
    assert count==1 and re.findall(rb"(?im)^\s*NSW\s*=\s*(\d+)",new)==[b"0"]
    previous=path/"run_vasp.sh"
    for name in ("INCAR","run_vasp.sh"):
        backup=info/(name+".before")
        if not backup.exists():
            write(backup,(path/name).read_bytes())
    write(path/"INCAR",new)
    write(previous,(HERE/"run_vasp.sh").read_bytes())
    return info


def replace_pending(path,job):
    fields=pending_fields(job,path)
    assert fields["NumTasks"]=="16" and fields["CPUs/Task"]=="1" and fields["TimeLimit"]=="20:00:00"
    assert fields["MinMemoryCPU"].upper()=="4G" and fields["Dependency"]=="(null)"
    require_pristine(path)
    _,stamp=gate(job,path)
    info=prepare(path)
    transaction=info/"replacement.json"
    assert not transaction.exists()
    rec=dict(old_job=job,workdir=str(path),gate=stamp,state="prepared")
    save(transaction,rec)
    write(path/".status",f"CPU_NORMAL_CUTOVER {job}\n".encode())
    cancel(job,path,stamp)
    rec.update(state="submitting",comment="tialzr-normal-replaces-"+job)
    save(transaction,rec)
    reply=run("sbatch","--parsable","--hold","--account="+fields["Account"],"--qos="+fields["QOS"],
              "--nice="+fields["Nice"],"--comment="+rec["comment"],"run_vasp.sh",cwd=path)
    new=reply.split(";")[0]
    assert new.isdigit()
    rec.update(state="queued_held",new_job=new)
    save(transaction,rec)
    new_fields=pending_fields(new,path)
    assert new_fields["NumNodes"]=="1-1" and new_fields["NumTasks"]=="16" and new_fields["CPUs/Task"]=="1"
    assert new_fields["MinCPUsNode"]=="16"
    assert new_fields["MinMemoryCPU"].upper()=="4G" and new_fields["TimeLimit"]=="20:00:00"
    assert new_fields["Priority"]=="0"
    write(path/".status",f"PENDING {new}\n".encode())
    run("scontrol","release",new)
    rec["state"]="released"
    save(transaction,rec)
    return new


def transfer(path, target, job):
    gpu_job,case,row=target
    require_pristine(path)
    assert not (case/"state.json").exists() and not (case/"cpu_overlap.json").exists()
    # Same immutable inputs and allowed solver/parallelization changes as the GPU worker.
    expected=json.loads(read(case/"source_hashes.json"))
    for f in ("INCAR","POSCAR","POTCAR","KPOINTS"):
        assert hashlib.sha256((path/f).read_bytes()).hexdigest()==expected[f]
        if f!="INCAR":
            assert (path/f).read_bytes()==(case/f).read_bytes()
    fields,stamp=gate(job,path)
    assert not (case/"state.json").exists() and not (case/"cpu_overlap.json").exists()
    evidence=dict(state="cancel_requested",id=row["id"],source=row["source"],job=job,
                  gpu_job=gpu_job,barrier=stamp,origin="CPU-to-GPU queue reconciliation")
    save(case/"cpu_overlap.json",evidence)
    # The GPU worker can reconcile this intent once Slurm records CANCELLED.
    cancel(job,path,stamp)
    return evidence


def reserve(path, marker, content):
    require_pristine(path)
    if not marker.exists():
        write(marker,content.encode())
    os.link(marker,path/".status")


def dispatcher_cycle():
    # Two subsequent sleeps cover the iteration already in flight and one full
    # iteration which observes the newly installed reservations.
    deadline=time.monotonic()+310
    sleeps=0
    with DISPATCH_LOG.open("rb") as log:
        log.seek(0,2)
        while sleeps<2:
            if time.monotonic()>=deadline:
                raise RuntimeError("Waiting for two ordinary dispatcher sleeps")
            sleeps+=log.read().count(b"Sleeping for")
            if sleeps<2:
                time.sleep(3)


def main(apply,pilot):
    assert HERE==RECOVERY/"cpu-normal-20261205" and run("id","-un")=="u2626"
    gpu=gpu_rows()
    live=queue()
    result={"scope":"existing defect-free ternary SPEs","pending":{},"staged":[],"gpu_transfers":{},
            "gpu_reserved":[],"skipped":{},"errors":{}}
    reservations={}
    held=[]
    for p in sorted(ROOT.glob("*/*/POSCAR")):
        path=p.parent
        rel=relative(path)
        if path.parent.name in ("defect","planar_defect") or not (path/"run_vasp.sh").is_file():
            continue
        marker=read(path/".status")
        if rel not in gpu and marker and not marker.startswith(("PENDING ","CPU_NORMAL_PREP ")):
            continue
        if set(p.read_text(errors="replace").splitlines()[5].split())!={"Ti","Al","Zr"}:
            continue
        if set(poscar_header(p))!={"Ti","Al","Zr"}:
            continue
        jobs=live.get(path,[])
        if jobs and (len(jobs)!=1 or jobs[0][1:]!=("PENDING","apollo")):
            result["skipped"][rel]=jobs
            continue
        target=gpu.get(rel)
        if jobs:
            old=jobs[0][0]
            if pilot and (target or held):
                continue
            if target:
                if marker!=f"PENDING {old}":
                    result["skipped"][rel]=marker
                elif apply:
                    try:
                        result["gpu_transfers"][rel]=transfer(path,target,old)
                    except Exception as exc:
                        result["errors"][rel]=repr(exc)
                else:
                    result["gpu_transfers"][rel]=old
            elif rel not in gpu:
                job_receipt=RECEIPTS/rel/"replacement.json"
                if job_receipt.exists() and json.loads(read(job_receipt)).get("new_job")==old:
                    continue
                held.append((path,old))
        elif pilot:
            continue
        elif rel in gpu:
            if target and not marker:
                job,case,_=target
                if apply:
                    try:
                        reserve(path,case/"cpu_reservation",f"GPU_RESERVED {job} {case}\n")
                        result["gpu_reserved"].append(rel)
                    except Exception as exc:
                        result["errors"][rel]=repr(exc)
                else:
                    result["gpu_reserved"].append(rel)
        elif not marker or marker=="CPU_NORMAL_PREP 20261205":
            if not apply:
                result["staged"].append(rel)
                continue
            info=RECEIPTS/rel
            info.mkdir(parents=True,exist_ok=True)
            own=info/"reservation"
            try:
                if not marker:
                    reserve(path,own,"CPU_NORMAL_PREP 20261205\n")
                assert own.samefile(path/".status")
                reservations[path]=own
            except Exception as exc:
                result["errors"][rel]=repr(exc)
    for path,old in held:
        rel=relative(path)
        try:
            result["pending"][rel]=[old,replace_pending(path,old)] if apply else [old]
        except Exception as exc:
            result["errors"][rel]=repr(exc)
    if reservations:
        print("Pending replacements processed. Checking dispatcher reservations.",flush=True)
        save(HERE/"migration-in-progress.json",result)
        dispatcher_cycle()
        live=queue()
        for path,own in reservations.items():
            rel=relative(path)
            try:
                assert own.samefile(path/".status") and not live.get(path)
                prepare(path)
                write(path/".status",b"RETRY\n")
                result["staged"].append(rel)
            except Exception as exc:
                result["errors"][rel]=repr(exc)
    result["counts"]={k:len(v) for k,v in result.items() if isinstance(v,(list,dict))}
    if apply:
        save(HERE/("migration-pilot.json" if pilot else "migration-result.json"),result)
    print(json.dumps(result,indent=2))
    if result["errors"]:
        raise SystemExit(1)


if __name__=="__main__":
    apply="--apply" in sys.argv[1:]
    lock=HERE/"migration.owner"
    if apply:
        lock.mkdir()
    try:
        main(apply,"--pilot" in sys.argv[1:])
    finally:
        if apply:
            lock.rmdir()
