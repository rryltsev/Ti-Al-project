"""Make the complete geometry-deduplicated scientific inventory, keeping candidates identifiable."""
import argparse
from collections import Counter
from io import TextIOWrapper
import json
from pathlib import Path
import shlex
import tempfile
from zipfile import ZipFile
from hashlib import sha256

from assemble_v4 import SPLITS, check, checked_summary, json_lines, sha, xyz


def run(v4):
    checked_summary(v4,"files")
    archive=v4/"trajectory_archive/gpu_trajectories.zip"
    target=v4/"full_union"
    check(not target.exists(),"Choose a fresh dataset")
    base={r["config_id"]:r for r in json_lines(v4/"membership.jsonl")}
    ledger=[]; geoms={}; parents={}; groups={}
    control_matches={}; skipped=Counter()
    with ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=v4) as temp:
        stage=Path(temp)/"union";stage.mkdir()
        s=json.loads(z.read("archive_summary.json"))
        for n,h in s["files"].items():
            check(sha256(z.read(n)).hexdigest()==h,"Invalid trajectory archive")
        raw=[json.loads(l) for l in z.read("frames.jsonl").splitlines()]
        frames={r["config_id"]:r for r in raw if r["split"]!="control"}
        with (stage/"all.extxyz").open("wb") as out,(stage/"archive_candidates.extxyz").open("wb") as extra:
            for split in SPLITS:
                for met,frame in xyz(v4/(split+".extxyz")):
                    r=dict(base.pop(met["config_id"]),dataset_role="curated",training_eligible=split=="train")
                    geoms[r["geometry_sha256"]]=r
                    parents[r["parent_group"]]=split
                    groups[r["split_group"]]=split
                    ledger.append(r);out.write(frame.encode())
            check(not base,"Unmatched curated membership")
            with TextIOWrapper(z.open("production.extxyz"),encoding="utf-8") as stream:
                for line in stream:
                    header=next(stream).rstrip("\r\n")
                    meta=dict(k.split("=",1) for k in shlex.split(header))
                    body="".join(next(stream) for _ in range(int(line)))
                    r=frames.pop(meta["config_id"])
                    prior=geoms.get(r["geometry_sha256"])
                    if prior:
                        check(prior["split"]==r["split"],"Cross-split geometry collision")
                        skipped["already_in_union"]+=1
                        continue
                    check(r["electronic_converged"] and r["curated_decision"]=="archive_only","Unexpected archive source")
                    for k,d in (("parent_group",parents),("split_group",groups)):
                        check(d.setdefault(r[k],r["split"])==r["split"],"Cross-split group")
                    r=dict(r,dataset_role="archive_candidate",training_eligible=False,use_energy=1,use_virial=1,
                           origin=f'gpu_{r["source_job"]}_trajectory',source_protocol="december")
                    frame=(line+header+' dataset_role="archive_candidate" training_eligible=false use_energy=1 use_virial=1\n'+body).encode()
                    out.write(frame);extra.write(frame);ledger.append(r);geoms[r["geometry_sha256"]]=r
            check(not frames,"Missing raw production frames")
        for r in raw:
            if r["split"]=="control":
                existing=geoms.get(r["geometry_sha256"])
                control_matches[r["config_id"]]=existing["config_id"] if existing else None
        with (stage/"membership.jsonl").open("w",encoding="utf-8",newline="\n") as out:
            for r in ledger: out.write(json.dumps(r,sort_keys=True)+"\n")
        summary=dict(frames=len(ledger),splits=dict(Counter(r["split"] for r in ledger)),
                     roles=dict(Counter(r["dataset_role"] for r in ledger)),
                     full_energy_force_stress=sum(bool(r["use_energy"] and r["use_virial"]) for r in ledger),
                     baseline_summary_sha256=sha(v4/"summary.json"),archive_sha256=sha(archive),
                     production_overlaps=dict(skipped),excluded_control_existing_ids=control_matches,
                     files={f.name:sha(f) for f in stage.iterdir()})
        (stage/"summary.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())
        stage.rename(target)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("curated",type=Path)
    print(json.dumps(run(p.parse_args().curated),indent=2))
