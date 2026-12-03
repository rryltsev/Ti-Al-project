"""Read-only Slurm and VASP snapshot, runnable from a clone with SSH access."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys


def collect():
    base = Path("/misc/home6/u2626/sacred_anchor_dataset")
    ops = base / "logs/tialzr_recovery_20261202"
    root = base / "dft_pipline_stage/dft_calculations_fast"

    def read(path):
        return path.read_text().strip() if path.is_file() else None

    def out(*args):
        return subprocess.check_output(args, universal_newlines=True, timeout=40).strip()

    if out("id", "-un") != "u2626":
        raise RuntimeError("The DFT series is on u2626")
    now = datetime.datetime.now().astimezone().isoformat()
    live = dict((r[0], r[1:]) for r in (line.split("|") for line in out(
        "squeue", "-h", "-u", "u2626", "-o", "%i|%j|%T|%r|%S|%Z").splitlines()))
    selected = json.loads((base / "logs/tialzr_priority_20261201/selected.json").read_text())
    result = []
    for target in selected:
        old, rel = target["id"], target["path"]
        job = read(ops / ("receipt." + old))
        folder = root / rel
        report = {"original": old, "workdir": rel, "retry_job": job,
                  "status": read(folder / ".status"), "outcome": read(ops / ("outcome." + old))}
        if job:
            report["slurm"] = out("sacct", "-nP", "-j", job, "-o",
                                  "JobIDRaw,JobName,State,ExitCode,DerivedExitCode,Start,End").splitlines()
            report["queue"] = live[job][:4] if job in live else None
            log = folder / ("slurm-" + job + ".out")
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 8192))
                    lines = stream.read().decode(errors="replace").splitlines()
                report["recent_scf"] = [l.strip() for l in lines if l.lstrip().startswith(("DAV:", "RMM:", "CG:"))][-1:]
        result.append(report)
    control = result[0]["retry_job"]
    held = [f.name.split(".")[1] for f in sorted(ops.glob("hold.*.jsonl"))]
    managers = {j: r[:4] for j, r in live.items() if r[0] == "dft_batcher_fast" and r[-1] == str(base)}
    profile = {j: read(ops / ("preflight." + j + ".ok")) for j in managers}
    verified = read(ops / ("canary.check." + str(control) + ".json"))
    restored = read(ops / "queue-priority.restored.json")
    return {"observed_at": now, "account": "u2626", "host": "umt.imm.uran.ru", "root": str(root),
            "operations_dir": str(ops), "managers": managers, "manager_library_checks": profile,
            "selected": result, "control_accepted": read(ops / "canary.validated"),
            "verification": json.loads(verified) if verified else None,
            "six_held": {j: live[j][:4] if j in live else None for j in held},
            "nice_reverted": json.loads(restored) if restored else None}


if __name__ == "__main__":
    if sys.argv[1:] == ["--on-cluster"]:
        print(json.dumps(collect(), indent=2, ensure_ascii=True))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--ssh", default="umt-u2626")
        parser.add_argument("--out", type=Path, help="Save a dated snapshot instead of printing JSON")
        args = parser.parse_args()
        output = subprocess.check_output(["ssh", "-o", "BatchMode=yes", args.ssh,
                                          "/usr/bin/python3 -B - --on-cluster"],
                                         input=Path(__file__).read_bytes(), timeout=120)
        payload = json.loads(output)
        if args.out:
            args.out.write_bytes((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        else:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
