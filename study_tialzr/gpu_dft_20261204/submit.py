"""Submit numbered, two-A100 20-hour blocks with durable Slurm receipts."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


RUN = Path("/misc/home6/u2626/tialzr-gpu-dft-20261204-02")
MAX_BLOCKS = 5


def run(*args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SBATCH_")}
    env["SLURM_TIME_FORMAT"] = "standard"
    p = subprocess.run(args, cwd=str(RUN), env=env, timeout=90, check=True,
                       stdout=subprocess.PIPE, universal_newlines=True)
    return p.stdout.strip()


def publish(path, data):
    """Publish complete JSON without replacing a concurrent intent or receipt."""
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                     prefix=".submission-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink()
            raise
    try:
        os.link(str(tmp), str(path))
    except FileExistsError:
        return False
    finally:
        tmp.unlink()
    return True


def script_hashes():
    names = {"block.sbatch", "worker.py", "submit.py", "manifest.json", "gpu-env.sh",
             "cpu_overlap.py", "validate.py"}
    for pattern in ("*.py", "*.sbatch", "*.sh"):
        names.update(p.name for p in RUN.glob(pattern) if p.is_file())
    return {name: hashlib.sha256((RUN / name).read_bytes()).hexdigest() for name in sorted(names)}


def paths(index):
    prefix = "submission.{:02d}.".format(index)
    return RUN / (prefix + "intent.json"), RUN / (prefix + "receipt.json")


def scheduler_matches(name, since):
    """Read both views; one matching id can appear in either or both views."""
    since = since.replace(microsecond=0)
    start = (since - dt.timedelta(seconds=5)).isoformat()
    end = (since + dt.timedelta(minutes=5)).isoformat()
    live = run("squeue", "-h", "-u", "u2626", "-n", name, "-o", "%i|%u|%j|%P|%Z|%V")
    history = run("sacct", "-nPX", "-u", "u2626", "-S", start, "--name", name, "-o",
                  "JobIDRaw,User,JobName%64,Partition,WorkDir%512,Submit")
    jobs = set()
    for row in (live + "\n" + history).splitlines():
        if not row.strip():
            continue
        jid, user, jobname, part, wd, stamp = (x.strip() for x in row.split("|"))
        if user == "u2626" and jobname == name and part == "v100" and Path(wd).resolve() == RUN:
            if not jid.isdigit() or not start <= stamp <= end:
                raise RuntimeError("Unexpected Slurm allocation with this block identity: " + row)
            jobs.add(jid)
    if len(jobs) > 1:
        raise RuntimeError("Multiple Slurm jobs match this block: " + ", ".join(sorted(jobs)))
    return next(iter(jobs), None)


def submit(index, previous=None):
    if not 1 <= index <= MAX_BLOCKS:
        raise ValueError("Block index must be in 1..5")
    if Path(__file__).resolve().parent != RUN or run("id", "-un") != "u2626":
        raise RuntimeError("Unexpected staging directory or UMT account")
    if index == 1:
        if previous is not None:
            raise ValueError("Initial block has no predecessor")
    elif not (previous and previous.isdigit() and previous == os.environ.get("SLURM_JOB_ID")):
        raise ValueError("Only the previous running block may request a continuation")
    hashes = script_hashes()
    if previous is not None:
        predecessor = json.loads(paths(index - 1)[1].read_text())
        if (predecessor["job_id"] != previous or predecessor["index"] != index - 1
                or predecessor["hashes"] != hashes or predecessor["workdir"] != str(RUN)):
            raise RuntimeError("Previous receipt, source code or manifest changed")

    name = "tazg26120402b{:02d}".format(index)
    expected = dict(index=index, previous=previous, job_name=name, hashes=hashes, workdir=str(RUN))
    command = ["sbatch", "--parsable", "--job-name=" + name, "--chdir=" + str(RUN),
               "--partition=v100", "--nodes=1", "--gres=gpu:a100:2", "--ntasks=2",
               "--cpus-per-task=8", "--time=20:00:00",
               "--no-requeue", "--export=ALL"]
    if previous:
        command += ["--dependency=afterany:" + previous]
    command += [str(RUN / "block.sbatch"), str(index)]
    expected["argv"] = command
    intent_path, receipt_path = paths(index)
    intent = dict(expected, submit_time=dt.datetime.now().replace(microsecond=0).isoformat())
    first = publish(intent_path, intent)
    if not first:
        intent = json.loads(intent_path.read_text())
        if any(intent.get(k) != v for k, v in expected.items()):
            raise RuntimeError("Existing intent differs from this block request")
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if (any(receipt.get(k) != v for k, v in intent.items())
                or not str(receipt.get("job_id", "")).isdigit()):
            raise RuntimeError("Receipt does not match submission intent")
        return receipt["job_id"]
    submitted = dt.datetime.strptime(intent["submit_time"], "%Y-%m-%dT%H:%M:%S")
    if first:
        # One process owns this submission. An uncertain RPC never causes a second sbatch.
        reply = run(*command)
        match = re.fullmatch(r"([0-9]+)(?:;[^;\s]+)?", reply)
        if not match:
            raise RuntimeError("Unrecognized sbatch reply. Re-run to reconcile the existing intent.")
        job = match[1]
    else:
        job = scheduler_matches(name, submitted)
        if job is None:
            raise RuntimeError("Submission intent exists. No matching Slurm record yet. No second job was submitted.")
    receipt = dict(intent, job_id=job)
    if not publish(receipt_path, receipt) and json.loads(receipt_path.read_text()) != receipt:
        raise RuntimeError("Conflicting Slurm receipt")
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int)
    parser.add_argument("previous_id", nargs="?")
    args = parser.parse_args()
    print(submit(args.index, args.previous_id), flush=True)
