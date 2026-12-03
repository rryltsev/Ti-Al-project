"""Compare atomic forces for the rejected/kept pairs in the frozen data manifest."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from compare_sources import HERE, STUDY, PANEL, OLD, CONVERSION, frames, matrix


def geometry_map(first, second, row):
    """Return first-to-second atom permutation and proper row-vector rotation."""
    h, el, pos = first
    k, el2, pos2 = second
    a, b = matrix(h, "Lattice"), matrix(k, "Lattice")
    f, g = pos[:, :3] @ np.linalg.inv(a), pos2[:, :3] @ np.linalg.inv(b)
    u, s, vh = np.linalg.svd(np.linalg.solve(a, b))
    rotation = u @ vh
    assert np.linalg.det(rotation) > 0
    assert np.isclose(float(row["principal_strain"]), np.max(np.abs(np.log(s))), atol=1e-10)
    target = np.array([float(row["distance_rms_A"]), float(row["distance_max_A"])])

    def check(order, shift):
        if not np.array_equal(el, el2[order]) or len(np.unique(order)) != len(el):
            return False
        delta = f - g[order] - shift
        delta -= np.rint(delta)
        delta -= delta.mean(axis=0)
        d = np.linalg.norm(delta @ a, axis=1)
        return np.allclose([np.mean(d**2)**0.5, d.max()], target, rtol=0, atol=1e-9)

    order = np.arange(len(el))
    if check(order, f[0]-g[0]):
        return order, rotation
    rare = min(("Ti", "Al", "Zr"), key=lambda name: np.count_nonzero(el == name))
    i = np.flatnonzero(el == rare)[0]
    for j in np.flatnonzero(el2 == rare):
        shift = f[i] - g[j]
        delta = f[:, None, :] - shift - g[None, :, :]
        delta -= np.rint(delta)
        dist = np.linalg.norm(delta @ a, axis=2)
        dist[el[:, None] != el2[None, :]] = np.inf
        order = dist.argmin(axis=1)
        if check(order, shift):
            return order, rotation
    raise ValueError("Cannot reproduce manifest alignment for " + row["config_id"])


def stats(records):
    out = {"n": len(records)}
    for k in ("F_component_rmse", "F_max_site", "stress_max_GPa", "stress_rms_six_GPa"):
        vec = np.array([r[k] for r in records])
        out[k] = dict(zip(("median", "p90", "p95", "max"), np.quantile(vec, [.5,.90,.95,1.])))
    out["F_pooled_component_rmse"] = float(np.average(
        [r["F_component_rmse"]**2 for r in records], weights=[r["atoms"] for r in records])**0.5)
    return out


def main():
    raw = gzip.decompress((HERE / "v1_geometry_only/manifest.csv.gz").read_bytes())
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    index = {r["config_id"]: r for r in rows}
    origin = {(r["source_protocol"], r["source_directory"], r["source_step"]): r["config_id"] for r in rows}
    loaded = {}
    for path, protocol in ((OLD / "fast_dataset_log.extxyz.gz", "october"),
                           (STUDY / "data/stage_all.extxyz.gz", "december"),
                           (HERE / "accepted_sqs/holdout.extxyz", "december")):
        for h, el, xyz in frames(path):
            if protocol == "october":
                identity = origin[(protocol, h["domain"]+"/"+h["source"], h["step"])]
            else:
                identity = "dec/" + h["config_id"]
            assert identity not in loaded
            loaded[identity] = (h, el, xyz)
    pairs = []
    for row in rows:
        if row["decision"] not in ("near_duplicate", "same_geometry"):
            continue
        source, ref = row["config_id"], row["representative"]
        assert index[ref]["decision"] == "kept" and row["split"] == index[ref]["split"]
        x, y = loaded[source], loaded[ref]
        order, q = geometry_map(x, y, row)
        residual = x[2][:, 3:] - y[2][order, 3:] @ q.T
        atom_f = np.linalg.norm(residual, axis=1)
        sigma = (matrix(x[0], "stress") - q @ matrix(y[0], "stress") @ q.T)*CONVERSION
        ix = int(atom_f.argmax())
        pairs.append(dict(config_id=source, representative=ref, decision=row["decision"],
                          domain=row["domain"], split=row["split"], atoms=len(order),
                          source_pair=row["source_protocol"]+"-"+index[ref]["source_protocol"],
                          distance_rms_A=float(row["distance_rms_A"]), distance_max_A=float(row["distance_max_A"]),
                          log_strain=float(row["principal_strain"]), F_component_rmse=float(np.mean(residual**2)**0.5),
                          F_max_site=float(atom_f[ix]), max_site=dict(index0=ix, element=x[1][ix]),
                          stress_rms_six_GPa=float(np.mean(sigma[np.triu_indices(3)]**2)**0.5),
                          stress_max_GPa=float(np.abs(sigma).max()), reorder=bool(np.any(order!=np.arange(len(order)))),
                          rotation_degrees=float(np.rad2deg(np.arccos(np.clip((np.trace(q)-1)/2,-1,1))))))
    dup = [r for r in pairs if r["decision"] == "near_duplicate"]
    exact = [r for r in pairs if r["decision"] == "same_geometry"]
    assert len(dup) == 262 and len(exact) == 13
    def grouped(key):
        groups = defaultdict(list)
        for r in dup:
            groups[r[key]].append(r)
        return {k: stats(val) for k,val in sorted(groups.items())}
    thresholds = {}
    for rmin, mmin in ((.025,.10),(.05,.25),(.10,.5)):
        filtered = [r for r in dup if r["F_component_rmse"] > rmin or r["F_max_site"] > mmin]
        thresholds[f"rmse_above_{rmin}_OR_site_above_{mmin}"] = {
            "count": len(filtered), "by_split": dict(Counter(r["split"] for r in filtered)),
            "by_domain": dict(Counter(r["domain"] for r in filtered))}
    for factor in (.5,.75):
        remaining = [r for r in dup if r["distance_rms_A"]<=.035*factor
                     and r["distance_max_A"]<=.10*factor and r["log_strain"]<=.002*factor]
        thresholds[f"geometry_limits_scaled_{factor}"] = {
            "still_near_original_representative": len(remaining), "forces_of_still_near": stats(remaining)}
    result = dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                  units_forces="eV/angstrom", proper_rotation_max_degrees=max(r["rotation_degrees"] for r in dup),
                  non_identity_permutations=sum(r["reorder"] for r in dup), all_near=stats(dup),
                  by_source_pair=grouped("source_pair"), by_domain=grouped("domain"), by_split=grouped("split"),
                  exact_geometry=stats(exact), sensitivity_original_pairs=thresholds,
                  largest_site_forces=sorted(dup,key=lambda r:r["F_max_site"],reverse=True)[:10],
                  largest_frame_rmse=sorted(dup,key=lambda r:r["F_component_rmse"],reverse=True)[:10])
    (HERE / "near_force_summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("sources",[(key,value["n"],value["F_component_rmse"],value["F_max_site"]) for key,value in result["by_source_pair"].items()])
    print("thresholds", [(k,v.get("count",v.get("still_near_original_representative"))) for k,v in thresholds.items()])
    print("worst",[(r["domain"],r["split"],r["F_component_rmse"],r["F_max_site"]) for r in result["largest_site_forces"][:4]])


if __name__ == "__main__":
    main()
