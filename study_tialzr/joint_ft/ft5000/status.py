"""Take one Slurm accounting snapshot of the submitted 5000-step series."""
import argparse
import datetime as dt
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Append the UTC+5 snapshot to status.jsonl")
    args = parser.parse_args()
    jobs = {}
    directories = {}
    for p in sorted(HERE.rglob("submission.json")):
        record = json.loads(p.read_bytes())
        job = str(record["job"])
        if not job.isdecimal() or record["host"] != "umt-u2626" or record["account"] != "u2626":
            raise ValueError(f"Unexpected series submission: {p}")
        jobs[job] = str(p.parent.relative_to(HERE).as_posix())
        stage_dir = "persist" if jobs[job].startswith("lora16/validation") else "job-" + job
        directories[job] = shlex.quote(record["remote"] + "/" + stage_dir)
    fields = "JobIDRaw,State,Elapsed,NodeList,ExitCode"
    raw = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "umt-u2626",
                          f"sacct -nPX -j {','.join(jobs)} -o {fields}"], check=True, capture_output=True,
                         text=True).stdout
    records = {}
    for line in raw.splitlines():
        job, state, elapsed, nodes, exit_code = line.split("|")
        if job in jobs:
            records[job] = dict(task=jobs[job], state=state, elapsed=elapsed, nodes=nodes, exit_code=exit_code)
    for job in jobs.keys() - records.keys():
        records[job] = dict(task=jobs[job], state="UNKNOWN")
    checks = []
    for job, directory in directories.items():
        if records[job]["state"] in {"RUNNING", "COMPLETED", "FAILED", "COMPLETING"}:
            checks.append(f'if test -d {directory}; then (cd {directory} && '
                          'step=$(if test -s lcurve.out; then tail -n 1 lcurve.out | awk \'{print $1}\'; fi) && '
                          'panels=$(find . -maxdepth 3 -type f -name validation.jsonl -printf ".") && '
                          f'printf "%s %s %s\\n" {job} "${{step:-0}}" "${{#panels}}"); fi')
    if checks:
        progress = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                                   "umt-u2626", "\n".join(checks)], check=True, capture_output=True, text=True)
        for line in progress.stdout.splitlines():
            job, logged_step, validation_sets = line.split()
            if int(logged_step):
                records[job]["last_logged_step"] = int(logged_step)
            if int(validation_sets):
                records[job]["completed_checkpoint_panels"] = int(validation_sets)
    stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=5))).isoformat(timespec="seconds")
    snapshot = dict(time=stamp, jobs=records)
    if args.record:
        with (HERE / "status.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(snapshot) + "\n")
    print(json.dumps(snapshot, indent=2))


if __name__ == "__main__":
    main()
