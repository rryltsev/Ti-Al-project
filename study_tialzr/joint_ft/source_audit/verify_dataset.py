"""Verify frozen split membership, hashes and label-aware exclusions on raw frames."""
import csv
import gzip
import hashlib
import io
import json
import sys
from collections import defaultdict

import numpy as np

from compare_sources import HERE, STUDY, frames, matrix, CONVERSION
from near_force_audit import geometry_map

sys.path.insert(0, str(STUDY / "joint_ft/data"))
import build_dataset as build


def main():
    folder = STUDY / "joint_ft/data"
    summary = json.loads((folder / "summary.json").read_text())
    for name, digest in summary["source_sha256"].items():
        assert build.digest(build.ROOT / name) == digest
    for name, digest in summary["file_sha256"].items():
        assert build.digest(folder / name) == digest
    records = list(csv.DictReader((folder / "manifest.csv").open(encoding="utf-8")))
    manifest = {r["config_id"]: r for r in records}
    old_csv = gzip.decompress((HERE / "v1_geometry_only/manifest.csv.gz").read_bytes())
    old = {r["config_id"]: r for r in csv.DictReader(io.StringIO(old_csv.decode("utf-8")))}
    assert len(manifest) == len(records) and manifest.keys() == old.keys()
    for key, r in manifest.items():
        assert (r["split"],r["split_group"]) == (old[key]["split"],old[key]["split_group"])
    origin = {(r["source_directory"],r["source_step"]):r["config_id"] for r in records if r["source_protocol"]=="october"}
    raw = {}
    for path in (build.LEGACY / "fast_dataset_log.extxyz.gz", STUDY / "data/stage_all.extxyz.gz", build.NEW):
        for h, el, xyz in frames(path):
            key = origin[(h["domain"]+"/"+h["source"], h["step"])] if "source" in h else "dec/"+h["config_id"]
            assert key not in raw
            raw[key] = (h,el,xyz)
    assert raw.keys() == manifest.keys()
    groups = defaultdict(set)
    minimum = {}
    kept = set()
    for split in ("train", "validation", "test"):
        m = np.inf
        for h, el, xyz in frames(folder / (split+".extxyz")):
            key = h["config_id"]
            r = manifest[key]
            assert r["decision"] == "kept" and r["split"] == split and key not in kept
            assert r["use_energy"] == r["use_virial"] == str(int(r["source_protocol"] == "december"))
            assert np.array_equal(raw[key][1],el) and np.array_equal(raw[key][2],xyz)
            kept.add(key)
            groups[r["split_group"]].add(split)
            cell = matrix(h, "Lattice")
            pos = xyz[:, :3] @ np.linalg.inv(cell)
            # Only distances below the preliminary shortest candidate can improve it.
            # The row vectors in these simulation cells exceed 5 A.
            i,j = np.triu_indices(len(pos),1)
            d = pos[i]-pos[j]
            d -= np.rint(d)
            trial = np.linalg.norm(d @ cell,axis=1)
            candidate = trial.min()
            cutoff = candidate/np.linalg.svd(cell,compute_uv=False).min()
            assert cutoff < .5, "Full image search needed for this cell"
            # A shorter image would require a fractional Euclidean norm below 0.5
            # and would already be represented by the componentwise nearest image.
            m = min(m,candidate)
        minimum[split] = float(m)
    assert kept == {key for key,r in manifest.items() if r["decision"]=="kept"}
    assert all(len(v)==1 for v in groups.values())
    checked = 0
    for r in records:
        if not r["representative"]:
            continue
        assert r["representative"] in kept and r["split"] == manifest[r["representative"]]["split"]
        a,b = raw[r["config_id"]], raw[r["representative"]]
        idx, rotation = geometry_map(a,b,r)
        diff = a[2][:,3:] - b[2][idx,3:] @ rotation.T
        rmse = np.mean(diff**2)**.5
        largest = np.max(np.linalg.norm(diff,axis=1))
        stress = matrix(a[0],"stress") - rotation @ matrix(b[0],"stress") @ rotation.T
        de = 1000 * abs(float(a[0]["energy"])-float(b[0]["energy"])) / len(idx)
        assert np.allclose([rmse,largest,de,CONVERSION*np.abs(stress).max()],
                           [float(r[k]) for k in ("force_component_rmse_eV_A","max_atom_force_difference_eV_A",
                                                 "abs_energy_difference_meV_atom","max_stress_difference_GPa")],
                           rtol=0,atol=1e-8)
        assert (r["decision"]=="exact_force_conflict") == (rmse>build.FORCE_COMPONENT_RMSE or largest>build.FORCE_MAX_VECTOR)
        checked+=1
    # Recreate the exact v1 panel from original records in the builder's published order.
    old_ids = set((HERE / "v1_geometry_only/test_ids.txt").read_text().splitlines())
    ordered = sorted(old_ids,key=lambda k:(old[k]["source_protocol"]!="december",
                   raw[k][0].get("source_stage","singlepoint")!="singlepoint",
                   old[k]["source_directory"],int(old[k]["source_step"]),k))
    panel = []
    for key in ordered:
        old_row = old[key].copy()
        for field in ("source_step", "use_energy", "use_virial"):
            old_row[field] = int(old_row[field])
        panel.append(build.output_frame((old_row,*raw[key])))
    old_text = "".join(panel)
    old_bytes = old_text.encode("utf-8")
    expected_hash = json.loads((HERE/"v1_geometry_only/summary.json").read_text())["file_sha256"]["test.extxyz"]
    assert hashlib.sha256(old_bytes).hexdigest() == expected_hash
    (HERE / "v1_geometry_only/test.extxyz.gz").write_bytes(gzip.compress(old_bytes,mtime=0))
    out = dict(v2_sha256=summary["file_sha256"], matched_v1_split_assignments=len(records),
               non_overlapping_groups=len(groups), independently_rematched_rejections=checked,
               source_identity_verified_for_kept=len(kept), minimum_interatomic_distance_A=minimum,
               recovered_v1_test_sha256_uncompressed=expected_hash,v1_test_atoms_order_verified=True)
    (HERE/"verified_v2.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
