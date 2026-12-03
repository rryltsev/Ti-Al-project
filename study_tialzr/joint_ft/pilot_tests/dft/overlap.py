"""Audit the frozen pilot panels against actual joint fit, validation, and test frames."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
from ase.io import iread

OUT = Path(__file__).resolve().parent
JOINT = OUT.parents[1]
STUDY = JOINT.parent
sys.path.insert(0, str(JOINT / "data"))
from build_dataset import near, geometry_sha


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def items(path, directories):
    for a in iread(path, format="extxyz"):
        h = a.info
        cid = h["config_id"]
        source = h.get("source_directory",h["parent_group"])
        parent = h["parent_group"]
        canon = directories.get(source,{})
        known = canon.get("parent_group",parent)
        group = h.get("split_group",known)
        if h["domain"]=="liquid" and "split_group" not in h:
            group = "|".join(group.split("|")[:-1])
        symbols = np.array(a.get_chemical_symbols())
        cell = a.cell.array
        frac = a.positions @ np.linalg.inv(cell)
        geom = geometry_sha(cell,frac,symbols)
        digests = {geom}
        for k in ("geometry_sha256","original_geometry_sha256"):
            if h.get(k):
                digests.add(h[k])
        forces = a.get_forces(apply_constraint=False)
        stress = a.get_stress(voigt=False,apply_constraint=False)
        meta = {"energy":str(a.get_potential_energy()),"stress":" ".join(str(v) for v in stress.flat)}
        frame = (None,meta,symbols,np.c_[a.positions,forces],cell,frac)
        yield dict(id=cid,source=source,parents={parent,known,group},group=group,
                   direct_id=cid.removeprefix("dec/"),geom=digests,composition=tuple(sorted(Counter(symbols).items())),
                   frame=frame)


def matches(sample, pool, check_near):
    found = {k:[] for k in ("id","geometry","near","source","parent")}
    for r in pool:
        if r["direct_id"]==sample["direct_id"]:
            found["id"].append(r["id"])
        if r["source"] == sample["source"]:
            found["source"].append(r["id"])
        if r["parents"] & sample["parents"]:
            found["parent"].append(r["id"])
        identical = bool(sample["geom"] & r["geom"])
        if check_near and r["composition"]==sample["composition"]:
            pair = near(sample["frame"],r["frame"])
            if pair:
                if pair["distance_max_A"]<2e-6 and pair["principal_strain"]<1e-7:
                    identical=True
                else:
                    found["near"].append(r["id"])
        if identical:
            found["geometry"].append(r["id"])
    return found


def main():
    dirs = {r["task"]:r for r in rows(STUDY.parent/"audit/status_2026-12-01/structures.csv")}
    pools = {s:list(items(JOINT/"data"/(s+".extxyz"),dirs)) for s in ("train","validation","test")}
    pilot = {s:list(items(STUDY/"data"/(s+".extxyz"),dirs)) for s in ("train","validation","test","legacy_test")}
    manifest = []
    summary = {}
    for split, tested in pilot.items():
        count = Counter()
        for sample in tested:
            row = dict(pilot_split=split,config_id=sample["id"],parent=sample["group"])
            for name, pool in pools.items():
                overlap = matches(sample,pool,True)
                for kind,ids in overlap.items():
                    col="joint_"+name+"_"+kind
                    count[col] += bool(ids)
                    row[col]=";".join(ids)
            if split in ("test","legacy_test"):
                # Training compositions of the old energy calibration are a separate exposure.
                overlap = matches(sample,pilot["train"],False)
                for kind in ("id","geometry","parent","source"):
                    col="OLS332_"+kind
                    row[col]=";".join(overlap[kind])
                    count[col]+= bool(overlap[kind])
                leakage = any(row["joint_"+sp+"_"+k] for sp in ("train","validation")
                              for k in ("id","geometry","near","source","parent"))
                row["independent_of_joint_fit_and_selection"] = int(not leakage)
                count["independent_of_joint_fit_and_selection"] += int(not leakage)
            manifest.append(row)
        summary[split]={"n_frames":len(tested),**dict(count)}
    columns=list(dict.fromkeys(key for r in manifest for key in r))
    with (OUT/"overlap.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(manifest)
    (OUT/"overlap.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    for split,c in summary.items():
        print(split,c["n_frames"],{k:v for k,v in c.items() if k!="n_frames" and v})


if __name__ == "__main__":
    main()
