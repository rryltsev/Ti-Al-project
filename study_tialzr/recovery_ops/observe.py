"""Print material changes until recovery needs attention or seven jobs are admitted."""
from pathlib import Path
import collections
import datetime
import json
import subprocess
import time


root = Path("/misc/home6/u2626/sacred_anchor_dataset")
ops = root / "logs/tialzr_recovery_20261202"
data = root / "dft_pipline_stage/dft_calculations_fast"
canary = data / "sqs_mod/alpha_Ti_Al19Ti94Zr15"
six = "21038255 21038256 21038257 21038631 21038646 21038648".split()


def read(path):
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return None


def snapshot():
    rows = subprocess.check_output(
        ["squeue", "-u", "u2626", "-h", "-o", "%i|%j|%T|%r|%Z"],
        universal_newlines=True, timeout=30).splitlines()
    jobs = {r[0]: r[1:] for r in (row.split("|") for row in rows)}
    managers = {i: v[1] for i, v in jobs.items() if v[0] == "dft_batcher_fast" and v[-1] == str(root)}
    worker_states = collections.Counter(v[1] for v in jobs.values() if v[-1].startswith(str(data) + "/"))
    key = read(ops / "receipt.21037058")
    markers = {f.name[8:]: read(f) for f in sorted(ops.glob("receipt.*"))}
    acceptance = read(ops / "canary.validated")
    verification = read(ops / ("canary.check." + str(key) + ".json"))
    tail = {}
    if key and (canary / ("slurm-" + key + ".out")).is_file():
        with (canary / ("slurm-" + key + ".out")).open(errors="replace") as f:
            log = f.read()
        tail = {"vasp_banner": "vasp.6." in log.lower(), "scf": any(
            line.lstrip().startswith(("DAV:", "RMM:", "CG:")) for line in log.splitlines()),
            "missing_lib": "error while loading shared libraries" in log}
    return {"time": datetime.datetime.now().astimezone().isoformat(),
            "controls": managers, "live": dict(worker_states), "receipts": markers,
            "six_held": [i for i in six if i in jobs and jobs[i][1:3] == ["PENDING", "JobHeldUser"]],
            "canary": key, "slurm": jobs.get(key, [])[:3], "status": read(canary / ".status"),
            "outcome": read(ops / "outcome.21037058"), "accepted": acceptance,
            "verification": json.loads(verification) if verification else None,
            "canary_log": tail}


if __name__ == "__main__":
    previous = None
    while True:
        state = snapshot()
        signature = {k: v for k, v in state.items() if k not in ("time", "live", "controls")}
        if signature != previous:
            print(json.dumps(state), flush=True)
            previous = signature
        if (len(state["receipts"]) == 8 and state["accepted"]) or (state["outcome"] or "").startswith("FAILED"):
            break
        if state["verification"] and not state["verification"]["ok"]:
            break
        time.sleep(60)
