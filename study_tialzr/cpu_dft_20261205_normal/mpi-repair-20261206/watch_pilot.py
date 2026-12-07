"""Check the CPU pilot and perform its conditional rollout from the UMT login host."""
import argparse
from collections import Counter
from datetime import datetime
import fcntl
import getpass
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

from rollout_after_probe import FIX, HERE, ROOT, login_lock, read, run, save

JOB = json.loads(read(FIX/"pilot.json"))["job"]
assert JOB.isdigit()
TAG = f"# tialzr-pilot-{JOB}-hourly"
REPORTS = FIX/"hourly"
TERMINAL_FAILURE = {"FAILED","CANCELLED","TIMEOUT","NODE_FAIL","OUT_OF_MEMORY","PREEMPTED",
                    "BOOT_FAIL","DEADLINE","REVOKED","SPECIAL_EXIT"}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def cron_lines():
    result = subprocess.run(["crontab","-l"], text=True, capture_output=True, timeout=20)
    if result.returncode == 1 and "no crontab for" in result.stderr and not result.stdout:
        return []
    result.check_returncode()
    return result.stdout.splitlines(keepends=True)


def configure_cron(minute=None):
    lines = cron_lines()
    kept = [line for line in lines if not line.rstrip().endswith(TAG)]
    if minute is not None:
        command = f"cd {FIX} && exec {sys.executable} -Bu {FIX}/watch_pilot.py --hourly"
        kept.append(f"{minute} * * * * /bin/bash -lc '{command}' >>{REPORTS}/cron.log 2>&1 {TAG}\n")
    if kept != lines:
        subprocess.run(["crontab","-"],input="".join(kept),text=True,check=True,timeout=20)
    assert [s for s in cron_lines() if s.rstrip().endswith(TAG)] == [s for s in kept if s.rstrip().endswith(TAG)]


def verified_retries():
    result = json.loads(read(FIX/"rollout.json"))
    expected = {}
    for name in ("migration-result.json","migration-pilot.json"):
        expected.update(json.loads(read(HERE/name))["pending"])
    expected.pop(result["pilot"]["case"])
    rows = result["restarted"]
    assert len(rows) == len(expected) == 26
    jobs = {}
    for row in rows:
        assert row["released"] and row["prior_job"] == expected[row["case"]][1]
        jobs[row["job"]] = str(ROOT/row["case"])
    assert len(jobs) == len({r["case"] for r in rows}) == 26
    states = {}
    for line in run("sacct","-nPX","-j",",".join(jobs),"-o","JobIDRaw,State,WorkDir%500").splitlines():
        job,state,path = line.split("|")
        assert jobs[job] == path
        states[job] = state
    for line in run("squeue","-h","-u","u2626","-o","%i|%T|%Z").splitlines():
        job,state,path = line.split("|",2)
        if job in jobs:
            assert jobs[job] == path
            states[job] = state
    assert set(states) == set(jobs), "Awaiting all 26 Slurm receipts"
    return {"new_jobs":states, "counts":dict(Counter(states.values()))}


def check(report):
    pilot = json.loads(read(FIX/"pilot.json"))
    assert pilot["job"] == JOB and getpass.getuser() == "u2626"
    case = ROOT/pilot["case"]
    acct = run("sacct","-nPX","-j",JOB,"-o","JobIDRaw,State,ExitCode,NodeList,WorkDir%500")
    if acct:
        job,raw,code,node,path = acct.split("|")
    else:
        job,raw,node,path = run("squeue","-h","-j",JOB,"-o","%i|%T|%N|%Z").split("|")
        code = None
    assert job == JOB and path == str(case)
    state = raw.split()[0].rstrip("+")
    receipt = json.loads(read(case/f"cpu-normal-{JOB}.json") or "{}")
    report.update(slurm=state,exit_code=code,node=node,
                  vasp=receipt.get("state","waiting"),mpi_ranks=receipt.get("mpi_ranks"),
                  nodes=receipt.get("nodes"),ialgo=receipt.get("ialgo"),
                  electronic_converged=receipt.get("summary",{}).get("electronic_converged"),
                  scf_steps=len(re.findall(r"(?m)^\s*DAV:\s*\d+",read(case/"OSZICAR"))),
                  submitted=sum(bool(json.loads(read(p)).get("job")) for p in FIX.glob("retry-*.json")))
    if state in TERMINAL_FAILURE or (state == "COMPLETED" and (code != "0:0" or receipt.get("state") == "failed")):
        log = read(case/f"slurm-{JOB}.out").splitlines()
        report.update(action="pilot_failed",reason=receipt.get("reason",raw),log_tail=log[-12:])
        return True
    if state != "COMPLETED":
        report["action"] = "waiting"
        return False
    if not (FIX/"rollout.json").is_file():
        completed = subprocess.run([sys.executable,"-Bu",str(FIX/"rollout_after_probe.py")],
                                   cwd=FIX,text=True,capture_output=True,timeout=600)
        if completed.returncode:
            raise RuntimeError(completed.stderr[-3000:] or completed.stdout[-3000:])
    report.update(verified_retries())
    report.update(action="rollout_verified",submitted=26)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hourly",action="store_true")
    parser.add_argument("--install-minute",type=int,choices=range(60))
    args = parser.parse_args()
    REPORTS.mkdir(exist_ok=True)
    with login_lock("watch.lock") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if args.install_minute is not None:
            configure_cron(args.install_minute)
            return
        report = {"time":now(),"job":JOB,"host":socket.gethostname(),
                  "source":"cron" if args.hourly else "slurm" if os.getenv("SLURM_JOB_ID") else "manual"}
        terminal = False
        try:
            terminal = check(report)
        except Exception as error:
            report.update(action="retry_on_next_check",error=repr(error))
        save(REPORTS/"latest.json",report)
        with (REPORTS/"history.jsonl").open("a") as history:
            history.write(json.dumps(report,sort_keys=True)+"\n")
        print(json.dumps(report),flush=True)
        if terminal and args.hourly:
            configure_cron()


if __name__ == "__main__":
    main()

