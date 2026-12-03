"""Read-only UMT probe. Run on the local host and redirect JSON to snapshot.json."""
from __future__ import print_function
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def slurm(args):
    return subprocess.check_output(args).decode("utf-8", "replace").splitlines()


def stamp(ts):
    return datetime.datetime.fromtimestamp(ts).astimezone().isoformat()


base = Path("/home/u2626/_scratch2/sacred_anchor_dataset").resolve()
root = base / "dft_pipline_stage/dft_calculations_fast"
start = stamp(datetime.datetime.now().timestamp())
dirs = {}
logs = {}
supervisors = {}
controller_dir = base / "logs/batcher_fast/slurm_out"
for f in sorted(controller_dir.glob("dft_batcher_fast_*.out")):
    controller = re.search(r"([0-9]+)\.out$", f.name).group(1)
    for lineno, line in enumerate(f.open(errors="replace"), 1):
        match = re.search(r"SUBMITTED:\s+(\S+)\s+-> job\s+(\d+)", line)
        if match:
            supervisors[match.group(2)] = (controller, match.group(1), line[1:20], lineno)

sig = {
    "missing_library": r"error while loading shared libraries|cannot open shared object file",
    "symbol_loader": r"(undefined symbol|symbol lookup error|version [^\n]+ not found \(required by)",
    "exec_failure": r"(execve?\(\)?.*failed|execvp.*error|command not found|execve\(\):|Unable to locate executable|failed to launch|Unable to launch|executable.*not found|Permission denied)",
    "hca": r"open_hca:.*(?:not found|ERROR)",
    "mpi_fatal": r"Fatal error in (?:PMPI|MPI)|MPI_ABORT was invoked|MPI_Init.*failed|BAD TERMINATION OF ONE OF YOUR APPLICATION PROCESSES",
    "oom": r"out[ _-]of[ _-]memory|oom[-_ ]kill|CUDA_ERROR_OUT_OF_MEMORY|std::bad_alloc",
    "timeout": r"DUE TO TIME LIMIT|task .* timed out",
    "signal_stop": r"STOPCAR.*LABORT|SIGUSR1|DUE TO SIGNAL",
    "scf_failure": r"electronic self.consistency was not achieved|electronic minimisation did not converge|EDDDAV: Call to ZHEGV failed|ZHEGV: call to ZHEGV failed|BRMIX: very serious problems",
    "vasp_fatal": r"ZBRENT: fatal error|VERY BAD NEWS|I REFUSE TO CONTINUE|internal error in subroutine|Error EDDDAV|ERROR FEXCP|ERROR FEXCF|ZPOTRF failed|ERROR: while reading|ERROR RSPHER|non[- ]hermitian|Sub-Space-Matrix is not hermitian|(^|\s)FATAL ERROR",
    "vasp_banner": r"^\s*vasp\.\d+\.\d+|executed on\s+Linux|^\s*running on\s+\d+\s+total cores",
    "scf_iteration": r"^\s*(?:DAV|RMM|CG|DMP|RMM-DIIS|SDA|CGA|SCA|EDDIAG):\s*\d+",
    "ionic_energy": r"^\s*\d+\s+(?:F=|T=)",
    "converged_ions": r"reached required accuracy",
    "code": r"(exited with exit code\s+[1-9]|VASP_EXIT_CODE=[1-9]|exited with return code\s+[1-9]|Segmentation fault|killed by signal|Bus error|forrtl: severe|Aborted \(core dumped\))",
}
patterns = {k: re.compile(p, re.I | re.M) for k, p in sig.items()}
selected = json.loads((base / "logs/tialzr_priority_20261201/selected.json").read_text())
misc_logs = []
for runner in sorted(root.glob("*/*/run_vasp.sh")):
    w = runner.parent
    rel = str(w.relative_to(root))
    marker = w / ".status"
    entries = {s.name: s for s in w.iterdir()}
    artifacts = {}
    for n in ["OUTCAR","OSZICAR","vasprun.xml","vaspout.h5","vaspout","CONTCAR",".inspect_vasp_processed","STOPCAR"]:
        if n in entries:
            stat = entries[n].stat()
            artifacts[n] = [stat.st_size, stamp(stat.st_mtime), entries[n].is_dir()]
    dirs[rel] = dict(status=marker.read_text(errors="replace").strip() if marker.is_file() else "",
                     status_mtime=stamp(marker.stat().st_mtime) if marker.is_file() else "",
                     artifacts=artifacts)
for dp, subdirs, files in os.walk(str(root)):
    for name in files:
        if not (name.startswith("slurm") and name.endswith((".out", ".err"))):
            continue
        f = Path(dp)/name
        rel = f.relative_to(root)
        wd = "/".join(rel.parts[:2])
        m = re.search(r"(?<!\d)(\d{6,})(?!\d)", name)
        if not m or wd not in dirs:
            misc_logs.append(str(rel))
            continue
        data = f.read_bytes()
        body = data.decode("utf-8", "replace")
        result = {}
        for k, pat in patterns.items():
            match = pat.search(body)
            if match:
                line_number = body.count("\n", 0, match.start()) + 1
                left = body.rfind("\n", 0, match.start())+1
                right = body.find("\n", match.end())
                result[k] = [line_number, body[left:right if right != -1 else None].strip()[:450]]
        libs = sorted(set(re.findall(r"error while loading shared libraries:\s*([^\s:]+)", body, re.I)))
        lines = [s.strip()[:360] for s in body.splitlines() if s.strip()]
        logs.setdefault(m.group(1), []).append(dict(dir=wd, rel=str(rel), size=len(data), mtime=stamp(f.stat().st_mtime), sha256=hashlib.sha256(data).hexdigest(), sig=result, libs=libs, tail=lines[-2:]))

cols = "JobID,JobName,Submit,Start,End,State,ExitCode,DerivedExitCode,ElapsedRaw,TimelimitRaw,Partition,NodeList,WorkDir".split(",")
rows = {}
for month in range(1, 13):
    month_start = "2026-%02d-01" % month
    month_end = "2026-%02d-01" % (month+1) if month < 12 else "now"
    for line in slurm(["sacct", "-nPX", "-u", "u2626", "-S", month_start, "-E", month_end, "-o", ",".join(cols)]):
        row = dict(zip(cols, line.split("|")))
        wd = row["WorkDir"]
        if "/sacred_anchor_dataset/dft_pipline_stage/dft_calculations_fast/" not in wd:
            continue
        rel = wd.rsplit("dft_calculations_fast/",1)[1]
        if rel not in dirs:
            continue
        row["dir"] = rel
        rows[row["JobID"]] = row
stepcols = ["JobID","JobName","State","ExitCode","ElapsedRaw","MaxRSS"]
steps = collections.defaultdict(list)
eligible = sorted(set(logs) | {k for k,r in rows.items() if "vasp" in r["JobName"].lower() or r["State"] not in ["COMPLETED", "PENDING"] or r["DerivedExitCode"] not in ("", "0:0")})
for i in range(0, len(eligible), 150):
    for line in slurm(["sacct", "-nP", "-j", ",".join(eligible[i:i+150]), "-o", ",".join(stepcols)]):
        row = dict(zip(stepcols, line.split("|")))
        job = row["JobID"]
        if "." in job:
            steps[job.partition(".")[0]].append(row)
print(json.dumps(dict(start=start, end=stamp(datetime.datetime.now().timestamp()), root=str(root),
                      dirs=dirs, logs=logs, misc_logs=misc_logs, accounts=rows, steps=steps,
                      supervisor=supervisors, direct=selected), separators=(",", ":")))
