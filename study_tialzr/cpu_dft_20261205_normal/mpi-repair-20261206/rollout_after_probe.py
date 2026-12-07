"""Apply the verified CPU launcher to the December 5 ternary SPE campaign on u2626."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys

FIX = Path(__file__).resolve().parent
sys.path.insert(0, str(FIX.parent))
from migrate import HERE, RECEIPTS, ROOT, gpu_rows, pending_fields, queue, read, run, save, write

OUTPUTS = set("CHG CHGCAR CONTCAR DOSCAR EIGENVAL IBZKPT OSZICAR OUTCAR PCDAT REPORT WAVECAR XDATCAR vaspout.h5 vasprun.xml STOPCAR".split())


def login_lock(name):
    # Both cron and its rollout child run on this host. Its local filesystem
    # supports advisory locks independently of the cluster's shared mounts.
    assert socket.gethostname().split(".")[0] == "umtnew"
    directory = Path("/tmp")/f"tialzr-21055419-{os.getuid()}"
    directory.mkdir(mode=0o700,exist_ok=True)
    info = directory.lstat()
    assert stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and info.st_mode & 0o077 == 0
    return (directory/name).open("a")


def verify_inputs(path, key):
    previous = (RECEIPTS/key/"INCAR.before").read_bytes()
    expected, count = re.subn(rb"(?im)^([ \t]*ALGO[ \t]*=[ \t]*)(?:Fast|Normal)\b",
                              rb"\g<1>Normal", previous)
    assert count == 1 and (path/"INCAR").read_bytes() == expected, key
    return {name: hashlib.sha256((path/name).read_bytes()).hexdigest()
            for name in ("INCAR", "POSCAR", "POTCAR", "KPOINTS")}


def check_pilot(pilot):
    case = ROOT/pilot["case"]
    job = pilot["job"]
    assert verify_inputs(case, pilot["case"]) == pilot["inputs"]
    receipt = json.loads(read(case/f"cpu-normal-{job}.json"))
    assert receipt["job"] == job and receipt["workdir"] == str(case)
    assert receipt["state"] == "accepted" and receipt["summary"]["electronic_converged"] is True
    assert run("sacct","-nPX","-j",job,"-o","JobIDRaw,State,ExitCode,WorkDir%500") == f"{job}|COMPLETED|0:0|{case}"
    assert (receipt["mpi_ranks"], receipt["nodes"], receipt["ialgo"]) == (16, 1, 38)
    log = read(case/f"slurm-{job}.out")
    assert re.findall(r"running\s+(\d+) mpi-ranks,\s+on\s+(\d+) nodes?", log) == [("16","1")]
    assert re.search(r"(?m)^\s*DAV:\s*1\s+\S+", log)
    assert re.search(r"\bIALGO\s*=\s*38\b", read(case/"OUTCAR"))
    return receipt


def archive_failed(key, old):
    path = ROOT/key
    assert read(path/".status") == "FAILED"
    assert run("sacct","-nPX","-j",old,"-o","JobIDRaw,State,WorkDir%500") == f"{old}|FAILED|{path}"
    assert json.loads(read(path/f"cpu-normal-{old}.json"))["state"] == "failed"
    assert "DAV:" not in read(path/f"slurm-{old}.out") and not read(path/"OSZICAR")
    dest = FIX/"archives"/key/old
    dest.mkdir(parents=True, exist_ok=True)
    for source in path.iterdir():
        if source.name in OUTPUTS or re.fullmatch(r"core\.\d+", source.name):
            target = dest/source.name
            assert not target.exists()
            source.rename(target)


def resume_job(key, old, script):
    path = ROOT/key
    tx = FIX/("retry-"+old+".json")
    if tx.exists():
        record = json.loads(read(tx))
        if "job" not in record and record.get("phase") != "submit_deferred":
            matches = [j for j,state,part in queue().get(path,[])
                       if state == "PENDING" and part == "apollo"
                       and f"Comment=tialzr-cpu-retry-{old}" in run("scontrol","show","job","-o",j).split()]
            assert len(matches) == 1, f"Cannot uniquely reconcile held submission: {tx}"
            record["job"] = matches[0]
            save(tx, record)
        if record.get("released"):
            return record
    else:
        assert not queue().get(path), key
        record = {"case":key, "prior_job":old, "inputs":verify_inputs(path,key)}
        archive_failed(key, old)
        write(path/"run_vasp.sh", script)
    if "job" not in record:
        assert not queue().get(path)
        record["phase"] = "submitting"
        save(tx,record)
        try:
            reply = run("sbatch","--parsable","--hold","--account=imet-2026-2","--qos=normal",
                        "--comment=tialzr-cpu-retry-"+old,"run_vasp.sh",cwd=path)
        except subprocess.CalledProcessError as error:
            message = error.output or ""
            if "Batch job submission failed" in message and any(term in message for term in
                    ("accounting/QOS policy","MaxSubmitJob","temporarily unable to accept job")):
                record.update(phase="submit_deferred",scheduler_error=message.strip())
                save(tx,record)
            raise
        record["job"] = reply.split(";")[0]
        assert record["job"].isdigit()
        save(tx,record)
    job = record["job"]
    if (record.get("release_intent") and
        any(line.split("|")[:2] == [job,str(path)] and line.split("|")[2] not in ("PENDING","")
            for line in run("sacct","-nPX","-j",job,"-o","JobIDRaw,WorkDir%500,State").splitlines())):
        record["released"] = True
        save(tx,record)
        return record
    fields = pending_fields(job,path)
    assert (fields["NumTasks"],fields["NumNodes"],fields["MinCPUsNode"]) == ("16","1-1","16")
    if fields["Priority"] == "0" and fields["Reason"] in ("JobHeldUser","None","Priority"):
        write(path/".status",f"PENDING {job}\n".encode())
        record["release_intent"] = True
        save(tx, record)
        run("scontrol","release",job)
    else:
        assert read(path/".status") == f"PENDING {job}"
    record["released"] = True
    save(tx, record)
    return record


def install_pending_bridge(held):
    # Slurm keeps an immutable copy of the old batch script for these four jobs.
    # It calls the shared entry point. Start their new wrapper in a login shell.
    entry = HERE/"launch.py"
    backup = FIX/"launch.before.py"
    if not backup.exists():
        assert hashlib.sha256(entry.read_bytes()).hexdigest() == "6bf6d0f18968a9c1c902b74ee7b7f092644d9bfd0d981d8c578afa424e1b7c21"
        write(backup, entry.read_bytes())
    body = backup.read_text()
    branch = 'if __name__=="__main__":\n'
    assert body.count(branch) == 1
    mapping = {j:str(p) for j,p in held.items()}
    code = (f'    held_paths = {mapping!r}\n'
            '    if held_paths.get(os.environ.get("SLURM_JOB_ID")) == str(Path.cwd()):\n'
            '        os.execv("/bin/bash", ["bash", str(Path.cwd()/"run_vasp.sh")])\n')
    write(entry, body.replace(branch, branch + code).encode())


def rollout():
    assert FIX == HERE/"mpi-repair-20261206" and run("id","-un") == "u2626"
    pilot = json.loads(read(FIX/"pilot.json"))
    evidence = check_pilot(pilot)
    main = json.loads(read(HERE/"migration-result.json"))
    first = json.loads(read(HERE/"migration-pilot.json"))
    failed = {**main["pending"], **first["pending"]}
    staged = set(main["staged"])
    scope = set(failed) | staged
    assert len(failed)==27 and len(scope)==124 and not scope.intersection(gpu_rows())
    held = {v["job"]:Path(v["path"]) for f in FIX.glob("hold-*.json")
            for v in [json.loads(read(f))]}
    assert all(str(p.relative_to(ROOT)) in staged for p in held.values())
    script = (FIX/"run_vasp.sh").read_bytes()
    assert hashlib.sha256(script).hexdigest() == pilot["wrapper"]
    for k in scope:
        verify_inputs(ROOT/k,k)
    for path in held.values():
        write(path/"run_vasp.sh",script)
    install_pending_bridge(held)
    for job,path in held.items():
        done = FIX/("released-"+job+".json")
        if done.exists():
            continue
        matches = queue().get(path,[])
        if (job,"PENDING","apollo") in matches:
            fields = pending_fields(job,path)
            if fields["Reason"]=="JobHeldUser":
                assert read(path/".status")==f"PENDING {job}"
                run("scontrol","release",job)
        else:
            assert run("sacct","-nPX","-j",job,"-o","JobIDRaw,WorkDir%500") == f"{job}|{path}"
        save(done, {"job":job,"workdir":str(path)})
    retries = [resume_job(k, ids[1], script) for k,ids in sorted(failed.items()) if k != pilot["case"]]
    live = queue()
    for k in sorted(staged):
        path = ROOT/k
        if path in held.values():
            continue
        if read(path/".status")=="WAIT_MPI_PILOT":
            assert path not in live
            write(path/"run_vasp.sh", script)
            write(path/".status", b"RETRY\n")
        else:
            assert (path/"run_vasp.sh").read_bytes()==script
    save(FIX/"rollout.json", {"pilot":pilot, "evidence":evidence, "restarted":retries,
                             "retained":list(held), "dispatcher":sorted(staged-{str(p.relative_to(ROOT)) for p in held.values()})})


if __name__ == "__main__":
    with login_lock("rollout.lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rollout()

