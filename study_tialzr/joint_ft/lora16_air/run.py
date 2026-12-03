"""Submit the native rank-16 training run on a CPU node and collect verified artifacts."""
import argparse
from datetime import datetime
import io
import json
from pathlib import Path
import shlex
import sys
import tarfile
import time

LOCAL=Path(__file__).resolve().parent
JOINT=LOCAL.parent
sys.path.insert(0,str(JOINT/"dpa4_air"))
import run as shared


def payload():
    split=JOINT/"data"
    summary=json.loads((split/"summary.json").read_bytes())
    files={}
    for s in ("train","validation","test"):
        p=split/(s+".extxyz")
        assert shared.checksum(p.read_bytes())==summary["file_sha256"][p.name]
        if s!="test":
            files["data/"+p.name]=p.read_bytes()
    for p in (LOCAL/"job.sbatch",LOCAL/"train.py",JOINT/"dpa4_air/runtime.sh",
              JOINT/"dpa4_air/prepare_joint.py",JOINT.parent/"dpa4/neo_input.json",JOINT.parent/"dpa4/evaluate.py"):
        files[p.name]=p.read_bytes()
    return files


def collect(record):
    sub=json.loads((record/"submission.json").read_bytes())
    job=sub["job"]
    work=sub["remote"]+"/job-"+job
    slurm=shared.ssh(sub["host"],f"sacct -nPX -j {job} -o JobIDRaw,State,ExitCode").decode().splitlines()
    assert f"{job}|COMPLETED|0:0" in slurm
    prefix="cd "+shlex.quote(work)+" && "
    raw=shared.ssh(sub["host"],prefix+"test -s completed.txt && sha256sum --quiet -c results.sha256 && cat results.sha256")
    hashes={n:d for d,n in (line.split(None,1) for line in raw.decode().splitlines())}
    assert {"adapter.pt","adapted.pt","checkpoints/model.ckpt-1000.pt","training-summary.json"}.issubset(hashes)
    for n in hashes:
        assert not Path(n).is_absolute() and ".." not in Path(n).parts
    blob=shared.ssh(sub["host"],prefix+"tar czf - "+" ".join(shlex.quote(n) for n in hashes))
    with tarfile.open(fileobj=io.BytesIO(blob),mode="r:gz") as tf:
        assert set(tf.getnames())==set(hashes)
        for name in hashes:
            data=tf.extractfile(name).read()
            assert shared.checksum(data)==hashes[name]
            p=LOCAL/"collected"/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(data)
    auditor=(LOCAL/"audit_weights.py").read_bytes()
    cmd="cd "+shlex.quote(sub["remote"])+' && source runtime.sh >/dev/null && OMP_NUM_THREADS=1 python - "$PRE" '+shlex.quote(work)
    audit=shared.ssh(sub["host"],cmd,auditor)
    audit_record=json.loads(audit)
    assert audit_record["steps"]==1000 and audit_record["raw_checkpoint_sha256"]==hashes["checkpoints/model.ckpt-1000.pt"]
    assert audit_record["verified_frozen_numel"]==4_994_624
    (LOCAL/"collected/saved-weights-audit.json").write_bytes(audit)
    hashes["saved-weights-audit.json"]=shared.checksum(audit)
    receipt=dict(job=job,workdir=work,files=hashes,slurm=slurm,auditor_sha256=shared.checksum(auditor))
    (LOCAL/"collected/train-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


def wait_for_completion(record):
    sub=json.loads((record/"submission.json").read_bytes())
    job=sub["job"]
    work=shlex.quote(sub["remote"]+"/job-"+job)
    last=None
    while True:
        body=shared.ssh(sub["host"],f"sacct -nPX -j {job} -o JobIDRaw,State,ExitCode; "
                        f"if test -d {work}; then cd {work}; tail -1 lcurve.out 2>/dev/null; "
                        "ls -t checkpoints/model.ckpt-*.pt 2>/dev/null | head -1; fi").decode().splitlines()
        status=next(s for s in body if s.startswith(job+"|")).split("|")[1]
        message=" ".join(s.strip() for s in body)
        if message!=last:
            line=datetime.now().astimezone().isoformat(timespec="seconds")+" "+message
            print(line,flush=True)
            with (LOCAL/"progress.log").open("a",encoding="utf-8") as logfile:
                logfile.write(line+"\n")
            last=message
        if status=="COMPLETED":
            return
        if status not in ("RUNNING","PENDING","COMPLETING","CONFIGURING"):
            raise RuntimeError(body)
        time.sleep(55)


def collect_restore():
    root=LOCAL/"verify-resume"
    sub=json.loads((root/"submission.json").read_bytes())
    prior=json.loads((LOCAL/"submission.json").read_bytes())
    job=sub["job"]
    slurm=shared.ssh(sub["host"],f"sacct -nPX -j {job} -o JobIDRaw,State,ExitCode").decode().splitlines()
    assert f"{job}|COMPLETED|0:0" in slurm
    work=sub["remote"]+"/job-"+job
    prefix="cd "+shlex.quote(work)+" && "
    manifest=shared.ssh(sub["host"],prefix+"test -s completed.txt && sha256sum --quiet -c results.sha256 && cat results.sha256")
    hashes={n:d for d,n in (line.split(None,1) for line in manifest.decode().splitlines())}
    assert set(hashes)=={"restart-equivalence.json","restore-verified.json"}
    documents={}
    for name,digest in hashes.items():
        blob=shared.ssh(sub["host"],prefix+"cat "+shlex.quote(name))
        assert shared.checksum(blob)==digest
        documents[name]=json.loads(blob)
        (root/name).write_bytes(blob)
    proof=documents["restore-verified.json"]
    assert proof["passed"] and proof["applied_updates"]==0 and proof["optimizer_groups"]>0
    assert proof["restored_optimizer_tensors"]>0 and proof["restored_parameter_tensors"]>0
    assert proof["completed_updates"]==proof["next_loop_index"]==proof["replayed_training_batches"]
    checkpoint=prior["remote"]+"/job-"+prior["job"]+"/checkpoints/model.ckpt-"+str(proof["completed_updates"])+".pt"
    assert proof["checkpoint"]==checkpoint and prior["host"]==sub["host"]
    assert shared.ssh(sub["host"],"sha256sum "+shlex.quote(checkpoint)).decode().split()[0]==proof["sha256"]
    saved_dir=LOCAL/"attempts"/prior["job"]
    saved_dir.mkdir(parents=True,exist_ok=True)
    local_checkpoint=saved_dir/Path(checkpoint).name
    if not local_checkpoint.exists() or shared.checksum(local_checkpoint.read_bytes())!=proof["sha256"]:
        blob=shared.ssh(sub["host"],"cat "+shlex.quote(checkpoint))
        assert shared.checksum(blob)==proof["sha256"]
        local_checkpoint.write_bytes(blob)
    prior_work=prior["remote"]+"/job-"+prior["job"]
    initial_files=("parameters.json","initial-equivalence.json","input.json","hardware.txt","lcurve.out")
    blob=shared.ssh(sub["host"],"tar -C "+shlex.quote(prior_work)+" -czf - "+" ".join(initial_files))
    initial_hashes={local_checkpoint.name:proof["sha256"]}
    with tarfile.open(fileobj=io.BytesIO(blob),mode="r:gz") as archive:
        assert set(archive.getnames())==set(initial_files)
        for filename in initial_files:
            data=archive.extractfile(filename).read()
            (saved_dir/filename).write_bytes(data)
            initial_hashes[filename]=shared.checksum(data)
    (saved_dir/"checkpoint-receipt.json").write_text(json.dumps(dict(job=prior["job"],
        completed_updates=proof["completed_updates"],files=initial_hashes),indent=2)+"\n")
    equiv=documents["restart-equivalence.json"]
    assert equiv["passed"] and len(equiv["checks"])>=5
    manifest=dict(job=job,workdir=work,slurm=slurm,files=hashes,checkpoint_sha256=proof["sha256"],
                  checkpoint=checkpoint,completed_updates=proof["completed_updates"])
    (root/"receipt.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(proof,indent=2))


def await_checkpoint(prior):
    """Wait for the first scheduled save to stop growing before dispatching the read-only verifier."""
    job=prior["job"]
    checkpoint=prior["remote"]+"/job-"+job+"/checkpoints/model.ckpt-500.pt"
    previous=None
    while True:
        response=shared.ssh(prior["host"],f"sacct -nPX -j {job} -o JobIDRaw,State; "
                            f"stat -c '%s %Y' {shlex.quote(checkpoint)} 2>/dev/null || true").decode().splitlines()
        if f"{job}|RUNNING" not in response:
            raise RuntimeError(f"The initial job stopped or is unavailable: {response}")
        info=next((line for line in response if "|" not in line),None)
        if info and info==previous and int(info.split()[0])>0:
            print(f"Stable checkpoint for job {job}: {info}",flush=True)
            return
        previous=info
        time.sleep(30 if info else 55)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("submit","inspect","collect","continue","verify-resume","collect-restore","collect-continuation","gpu-resume","collect-gpu"))
    parser.add_argument("--account",choices=("u2626",),default="u2626")
    parser.add_argument("--host",default="umt-u2626")
    parser.add_argument("--remote",default="/misc/home6/u2626/tialzr-joint-v2-lora16-air-ft-20261203-01")
    parser.add_argument("--when-checkpoint-ready",action="store_true")
    parser.add_argument("--when-complete",action="store_true")
    args=parser.parse_args()
    if args.action=="collect-restore":
        collect_restore()
    elif args.action in ("collect","collect-continuation","collect-gpu"):
        record={"collect":LOCAL,"collect-continuation":LOCAL/"continuation","collect-gpu":LOCAL/"gpu-resume"}[args.action]
        if args.when_complete:
            wait_for_completion(record)
        collect(record)
    elif args.action=="gpu-resume":
        prior=json.loads((LOCAL/"continuation/submission.json").read_bytes())
        record=LOCAL/"gpu-resume"
        record.mkdir(exist_ok=True)
        files=payload()
        files["job.sbatch"]=(LOCAL/"gpu_resume.sbatch").read_bytes()
        files["cpu_reference.py"]=(LOCAL/"cpu_reference.py").read_bytes()
        files["locate_checkpoint.py"]=(LOCAL/"locate_checkpoint.py").read_bytes()
        files["predecessor.txt"]=(prior["remote"]+"/job-"+prior["job"]+"\n").encode()
        shared.dispatch(args,record,files)
    elif args.action in ("continue","verify-resume"):
        prior=json.loads((LOCAL/"submission.json").read_bytes())
        verify=args.action=="verify-resume"
        root=LOCAL/("verify-resume" if verify else "continuation")
        root.mkdir(exist_ok=True)
        files=payload()
        if verify:
            files["job.sbatch"]=(LOCAL/"verify_resume.sbatch").read_bytes()
            files["verify_resume.py"]=(LOCAL/"verify_resume.py").read_bytes()
            staged=json.loads((LOCAL/"continuation/submission.json").read_bytes())
            assert shared.checksum(files["train.py"].replace(b"\r\n",b"\n"))==staged["sha256"]["train.py"]
            if args.when_checkpoint_ready:
                assert not (root/"submission.json").exists() and not (root/"submit_intent.json").exists()
                await_checkpoint(prior)
        else:
            files["job.sbatch"]=(LOCAL/"continue_job.sbatch").read_bytes().replace(
                b"#SBATCH --nodes=1",f"#SBATCH --dependency=afterany:{prior['job']}\n#SBATCH --nodes=1".encode())
        files["locate_checkpoint.py"]=(LOCAL/"locate_checkpoint.py").read_bytes()
        files["predecessor.txt"]=(prior["remote"]+"/job-"+prior["job"]+"\n").encode()
        shared.dispatch(args,root,files)
    elif args.action=="inspect":
        print(json.dumps({n:shared.checksum(b) for n,b in payload().items()},indent=2))
    else:
        shared.dispatch(args,LOCAL,payload())
