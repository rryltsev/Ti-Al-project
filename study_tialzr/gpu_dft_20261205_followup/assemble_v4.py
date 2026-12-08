"""Append the qualified follow-up export to frozen joint v3, retaining its splits."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"gpu_dft_20261205_normal60"))
from assemble_dataset import SPLITS, checked_summary, json_lines, sha, xyz, check


def assemble(base, increment, target):
    old = checked_summary(base, "files")
    new = checked_summary(increment, "files")
    check(old["version"] == "joint-ternary-v3-21050606-bcc-reviewed", "Unexpected base")
    check(new["frozen_manifest_sha256"] == old["frozen_manifest_sha256"], "Frozen lineage mismatch")
    parents, groups, geometries, ids = {}, {}, {}, set()
    counts, added, full = Counter(), Counter(), Counter()
    records = []
    base_rows = {r["config_id"]:r for r in json_lines(base/"membership.jsonl")}
    audit = json_lines(increment/"membership.jsonl")
    candidates = {r["geometry_sha256"]:r for r in audit if r["file"]}
    check(len(candidates) == sum(bool(r["file"]) for r in audit), "Duplicate emitted candidate")
    check(all(r["decision"] == "add" and not r["replaces"] for r in candidates.values()), "Unexpected replacement")
    check(not target.exists(), "Choose a fresh output directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        stage = Path(temporary)/"dataset"
        stage.mkdir()
        for split in SPLITS:
            name = split + ".extxyz"
            with (stage/name).open("wb") as stream:
                for folder in (base,increment):
                    for meta,frame in xyz(folder/name):
                        gid, ident = meta["geometry_sha256"], meta["config_id"]
                        if folder == base:
                            row = base_rows.pop(ident)
                        else:
                            row = dict(candidates.pop(gid), config_id=ident, origin="gpu_21052311",
                                       domain=meta["domain"], source_job=meta["source_job"],
                                       source_directory=meta["source_directory"], source_stage=meta["source_stage"],
                                       use_energy=int(meta["use_energy"]), use_virial=int(meta["use_virial"]))
                            check(str(row["source_job"]) == "21052311","Unexpected source")
                            added[split] += 1
                        check(ident not in ids and gid not in geometries,"Duplicate ID or geometry")
                        check(row["file"] == name and row["split"] == meta.get("split",split) == split and
                              row["geometry_sha256"] == gid, "Mismatched membership")
                        for field,index in (("parent_group",parents),("split_group",groups)):
                            key = row[field]
                            check(key == meta[field] and index.setdefault(key,split) == split, "Split leakage")
                        ids.add(ident)
                        geometries[gid] = split
                        counts[split] += 1
                        full[split] += bool(row["use_energy"] and row["use_virial"])
                        stream.write(frame.encode())
                        records.append(row)
        check(not base_rows and not candidates, "Incomplete export")
        for row in audit:
            for field,index in (("parent_group",parents),("split_group",groups),("geometry_sha256",geometries)):
                check(index.get(row[field],row["split"]) == row["split"],"Trajectory intersects another split")
        with (stage/"membership.jsonl").open("w",encoding="utf8",newline="\n") as out:
            for row in records:
                out.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
        summary = dict(version="joint-ternary-v4-GPU21050606-21052311",total_frames=len(records),
                       frames=dict(counts),full_energy_force_stress=dict(full),base_version=old["version"],
                       base_frames=old["total_frames"],base_summary_sha256=sha(base/"summary.json"),
                       additional_export_sha256=sha(increment/"summary.json"),
                       followup_manifest_sha256=new["source_manifest_sha256"],additions=dict(added),
                       split_groups=len(groups),parent_groups=len(parents),
                       files={p.name:sha(p) for p in sorted(stage.iterdir())})
        (stage/"summary.json").write_bytes((json.dumps(summary,indent=2)+"\n").encode())
        stage.rename(target)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "increment", "target"):
        parser.add_argument(name,type=Path)
    print(json.dumps(assemble(**vars(parser.parse_args())),indent=2))
