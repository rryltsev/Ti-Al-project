"""Hourly on-cluster reports. The timer keeps running inside long VASP calculations."""
from collections import Counter
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def atomic(path, content):
    temp = path.with_name("." + path.name + ".tmp")
    temp.write_text(content)
    os.replace(temp,path)


def last_iteration(attempt):
    for name in ("OSZICAR","vasp.log"):
        path = Path(attempt)/name
        if not path.is_file():
            continue
        with path.open("rb") as f:
            offset = max(0, path.stat().st_size - 65536)
            f.seek(offset)
            tail = f.read().decode(errors="replace")
        electronic = re.findall(r"^\s*(DAV|RMM|CG):\s*(\d+)\s+\S+\s+(\S+)", tail, re.M)
        ionic = re.findall(r"^\s*(\d+)\s+F=",tail,re.M)
        if electronic:
            algo, step, delta = electronic[-1]
            return dict(method=algo, scf=int(step), last_delta_eV=delta,
                        completed_ionic_steps=int(ionic[-1]) if ionic else (0 if offset==0 else None))
    return {}


def cpu_states(rows):
    jobs = [str(r["cpu_job"]) for r in rows if r.get("cpu_job")]
    if not jobs:
        return {}
    data = subprocess.check_output(["sacct","-nPX","-j",",".join(jobs),"-o","JobIDRaw,State%40"],
                                   text=True, timeout=20)
    return dict(line.strip().split("|",1) for line in data.splitlines() if line.strip())


class Progress:
    def __init__(self, root, rows, job, start, end, period=3600):
        self.root, self.rows, self.job = root, rows, job
        self.start, self.end, self.period = start, end, period
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._watch, name="hourly-status", daemon=True)
        self.folder = root/"reports"
        self.folder.mkdir(exist_ok=True)

    def emit(self, event):
        current = time.time()
        cases, counts = [], Counter()
        try:
            accounting = cpu_states(self.rows)
            accounting_error = ""
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            accounting, accounting_error = {},str(exc)
        for row in self.rows:
            state = read_json(self.root/"cases"/row["id"]/"state.json")
            status = state.get("state","waiting")
            item = dict(id=row["id"],mode=row["mode"],split=row["split"],state=status)
            if row["split"] != "control":
                counts[status] += 1
            if row.get("cpu_job"):
                job = str(row["cpu_job"])
                item.update(cpu_job=job, cpu_state=accounting.get(job,"unknown"))
            if state.get("error"):
                item["reason"] = state["error"]
            if status == "running" and state.get("workdir"):
                item["iteration"] = last_iteration(state["workdir"])
                item["since"] = state.get("time")
            cases.append(item)
        elapsed = max(0,int(current-self.start))
        summary = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
                       event=event, job=self.job, elapsed_s=elapsed, remaining_s=max(0,int(self.end-current)),
                       production=dict(counts), total_production=sum(counts.values()), control=cases[0]["state"],
                       cpu_accounting_error=accounting_error, cases=cases)
        headline = ("{time} {event} job={job} elapsed_h={elapsed:.2f} remaining_h={remain:.2f}"
                    " control={control} production={counts}").format(
            elapsed=elapsed/3600, remain=summary["remaining_s"]/3600, counts=dict(counts), **summary)
        lines = [headline]
        for c in cases:
            detail = json.dumps(c["iteration"], separators=(",",":")) if c.get("iteration") else c.get("reason","")
            cpu = " CPU {} {}".format(c["cpu_job"], c["cpu_state"]) if c.get("cpu_job") else ""
            lines.append("{id:38s} {mode:5s} {state:24s}".format(**c)+cpu+" "+detail)
        data = json.dumps(summary, ensure_ascii=False, allow_nan=False)
        with (self.folder/"hourly.jsonl").open("a") as f:
            f.write(data+"\n")
            f.flush()
            os.fsync(f.fileno())
        atomic(self.folder/"latest.json", data+"\n")
        atomic(self.folder/"latest.txt", "\n".join(s.rstrip() for s in lines)+"\n")
        print("\n".join(s.rstrip() for s in lines),flush=True)

    def _watch(self):
        tick = self.start + self.period
        while not self.stop.wait(max(0,tick-time.time())):
            try:
                self.emit("hourly")
            except Exception as exc:
                print("Hourly report error:",repr(exc),flush=True)
            tick += self.period

    def begin(self):
        self.emit("started")
        self.thread.start()

    def finish(self, event):
        self.stop.set()
        self.thread.join()
        self.emit(event)
