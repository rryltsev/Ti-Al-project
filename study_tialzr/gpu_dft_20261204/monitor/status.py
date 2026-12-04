"""Read the dual-A100 Ti-Al-Zr campaign from a UMT login node (Python 3.6+)."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import subprocess


RUN = Path("/misc/home6/u2626/tialzr-gpu-dft-20261204-02")


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def slurm(command, columns):
    data = subprocess.check_output(command, universal_newlines=True, timeout=40)
    rows = {}
    for line in data.splitlines():
        parts = line.strip().split("|")
        if len(parts) != len(columns) + 1:
            raise ValueError("Unexpected Slurm output: " + line)
        rows[parts[0]] = dict(zip(columns, parts[1:]))
    return rows


def main():
    manifest = read(RUN / "manifest.json")["rows"]
    receipts = [read(p) for p in sorted(RUN.glob("submission.??.receipt.json"))]
    blocks = {str(r["job_id"]): r["index"] for r in receipts}
    live = slurm(["squeue", "-h", "-u", "u2626", "-o", "%i|%j|%T|%M|%S|%R|%b|%Z"],
                 ["name", "state", "elapsed", "start", "node_or_reason", "requested_gres", "workdir"])
    for job, row in live.items():
        if row["workdir"] == str(RUN) and row["name"].startswith("tazg26120402b"):
            blocks[job] = int(row["name"].split("b")[-1])
    cpu = {str(r["cpu_job"]): r["source"] for r in manifest if r.get("cpu_job")}
    jobs = sorted(set(cpu) | set(blocks))
    acct = slurm(["sacct", "-nPX", "-j", ",".join(jobs), "-o",
                  "JobIDRaw,State%48,Start,End,Elapsed,ExitCode,AllocTRES%256,NodeList%128"],
                 ["state", "start", "end", "elapsed", "exit", "allocated_tres", "node"])
    info = []
    for job, index in sorted(blocks.items(), key=lambda entry: entry[1]):
        info.append(dict(index=index, job=job, squeue=live.get(job), sacct=acct.get(job),
                         allocation=read(RUN / ("allocation-" + job + ".json")) or None))
    production, progress, control = Counter(), [], {}
    for row in manifest:
        folder = RUN / "cases" / row["id"]
        state = read(folder / "state.json")
        status = state.get("state", "waiting")
        if row["split"] == "control":
            summaries = sorted(folder.glob("attempt-*/qualification.json"))
            control = dict(state=status, qualification=read(summaries[-1]) if summaries else None,
                           error=state.get("error"))
        else:
            production[status] += 1
        if status == "running":
            job = state["job"]
            progress.append(dict(case=row["id"], job=job, mode=row["mode"], started=state.get("time"),
                                 scheduler_state=live.get(job, acct.get(job, {})).get("state", "UNKNOWN")))
    cpu_jobs = []
    for job, source in sorted(cpu.items()):
        state = live.get(job, acct.get(job, {})).get("state", "UNKNOWN")
        cpu_jobs.append(dict(job=job, source=source, scheduler_state=state))
    print(json.dumps(dict(timestamp=datetime.now().astimezone().isoformat(), root=str(RUN),
                          blocks=info, control=control, accepted_production=production["accepted"],
                          production_total=sum(production.values()), production_states=dict(production),
                          in_progress=progress,
                          cpu_scheduler_states=dict(Counter(j["scheduler_state"] for j in cpu_jobs)),
                          cpu_jobs=cpu_jobs), indent=2))


if __name__ == "__main__":
    main()
