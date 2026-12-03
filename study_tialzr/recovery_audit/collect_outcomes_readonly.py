"""Supplement accounting with controller states, archives and current OUTCAR footer."""
import datetime
import json
from pathlib import Path
import re

base = Path("/home/u2626/_scratch2/sacred_anchor_dataset").resolve()
root = base / "dft_pipline_stage/dft_calculations_fast"
central = base/"logs/batcher_fast/dft_batcher_fast.log"
events = []
prior_job = {}
for num, line in enumerate(central.open(errors="replace"), 1):
    date, text = line[1:20], line[21:].strip()
    m = re.search(r"CHECK:\s+(\S+)\s+job\s+(\d+)", text)
    if m:
        prior_job[m.group(1)] = [m.group(2), date]
    m = re.search(r"(?:FAILED|DONE):\s+(\S+)\s+-\s+(.*)", text)
    if m:
        rel, outcome = m.groups()
        job, date_check = prior_job.get(rel, ["", ""])
        if date_check != date:
            job = ""
        events.append([num,date,rel,job,outcome])
        continue
    if re.search(r"OOM DETECTED|GPU OOM|TIME LIMIT:|No more retry options|RETRY LAUNCH|FAILED SUBMIT", text):
        events.append([num,date,"","",text])
dirs = {}
for c in sorted(root.glob("*/*/run_vasp.sh")):
    d = c.parent
    rel = str(d.relative_to(root))
    archive = d/"vaspout"
    arch = {f.name: [f.stat().st_size,datetime.datetime.fromtimestamp(f.stat().st_mtime).astimezone().isoformat()] for f in archive.glob("*.h5")} if archive.is_dir() else {}
    out = d/"OUTCAR"
    footer = False
    if out.exists():
        with out.open("rb") as fd:
            fd.seek(max(0, out.stat().st_size - 32768))
            footer = b"Voluntary context switches:" in fd.read()
    dirs[rel]=dict(archives=arch,footer=footer)
print(json.dumps(dict(captured=datetime.datetime.now().astimezone().isoformat(),events=events,dirs=dirs,
                     fallback_logs=[str(f.relative_to(base)) for f in (base/"logs/batcher_fast/slurm_out").glob("slurm*.*")])))
