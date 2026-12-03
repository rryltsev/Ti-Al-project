"""Summarize persistent per-directory inspector actions and alternate Slurm stdout paths."""
import collections
import datetime
import json
import os
import re
from pathlib import Path

base = Path("/home/u2626/_scratch2/sacred_anchor_dataset").resolve()
root = base/"dft_pipline_stage/dft_calculations_fast"
inspector = collections.defaultdict(list)
for f in sorted((base/"logs/slurm_out").glob("run_inspect_vasp_*.out")):
    body = f.read_text(errors="replace")
    for match in re.finditer(r"^Calculation:\s+\S+/dft_calculations_fast/(\S+)\s*\n((?:(?!^Calculation:)[\s\S])*)", body, re.M):
        rel, block = match.groups()
        actions = [s.strip() for s in block.splitlines() if any(token in s for token in ("ACTION:", "Previous status removed", "Ready for rerun", "FAILED status preserved", "POSCAR updated from CONTCAR", "ERROR:", "Prepared for", "Prepared as", "removed and", "prepared for"))]
        if not actions:
            continue
        job = f.stem.rsplit("_", 1)[-1]
        status = re.search(r"^Status:\s*([^\n]+)", block, re.M)
        inspector[rel].append(dict(job=job, path=str(f.relative_to(base)), line=body.count("\n", 0, match.start())+1,
                                  status=status.group(1) if status else "", actions=actions))
outside = []
for dp, ds, fs in os.walk(str(base)):
    if str(root) in dp:
        ds[:] = []
        continue
    for n in fs:
        if re.fullmatch(r"slurm[-_]\d+\.(?:out|err)", n):
            outside.append(str((Path(dp)/n).relative_to(base)))
print(json.dumps(dict(captured=datetime.datetime.now().astimezone().isoformat(),inspector=inspector,
                      outside_work_tree=outside),separators=(",",":")))
