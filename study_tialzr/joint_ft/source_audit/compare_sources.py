"""Compare same-geometry October labels and accepted December DFT. No fitting."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
import shlex

import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent
PANEL = STUDY / "analysis/fm_pair_panel"
OLD = PANEL / "refs/legacy_fast_202610"
STRICT = {"Ti", "Al", "Zr"}
CONVERSION = 160.21766208  # eV/A^3 to GPa


def frames(path, positions_only=False):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            n = int(line)
            h = dict(s.split("=", 1) for s in shlex.split(next(stream)))
            records = [next(stream).split() for _ in range(n)]
            el = np.array([r[0] for r in records])
            if set(el) == STRICT:
                allowed = {"species:S:1:pos:R:3:forces:R:3"}
                if positions_only:
                    allowed.add("species:S:1:pos:R:3")
                if h["Properties"] not in allowed:
                    raise ValueError(h["Properties"])
                yield h, el, np.array([r[1:] for r in records], float)


def matrix(h, key):
    return np.fromstring(h[key], sep=" ").reshape(3, 3)


def matched_indices(target, candidate):
    """Map target atoms to October indices, using species and periodic positions."""
    h, elements, xyz = target
    ch, ce, cx = candidate
    cell = matrix(h, "Lattice")
    if not np.allclose(cell, matrix(ch, "Lattice"), rtol=0, atol=2e-6):
        return None
    if Counter(elements) != Counter(ce):
        return None
    inv = np.linalg.inv(cell)
    reorder = np.empty(len(elements), int)
    for el in set(elements):
        a, b = np.flatnonzero(elements == el), np.flatnonzero(ce == el)
        delta = (xyz[a, None, :3] - cx[None, b, :3]) @ inv
        dist = np.linalg.norm((delta - np.rint(delta)) @ cell, axis=-1)
        best = dist.argmin(axis=1)
        if len(np.unique(best)) != len(a) or dist[np.arange(len(a)), best].max() >= 2e-6:
            return None
        reorder[a] = b[best]
    return reorder


def main():
    with (OLD / "overlap_vs_primary.csv").open() as f:
        audited = {r["primary_geometry_sha256"] for r in csv.DictReader(f)
                   if set(r["elements"].split("-")) == STRICT}
    with (OLD / "dft_analysis_step2.csv").open() as f:
        states = {(r["category"] + "/" + r["structure"]): r["status"]
                  for r in csv.DictReader(f, delimiter=";")}
    targets = {}
    for f in (STUDY / "data/stage_all.extxyz.gz", HERE / "accepted_sqs/holdout.extxyz"):
        for h, el, xyz in frames(f):
            if h["geometry_sha256"] in audited or f.name == "holdout.extxyz":
                targets.setdefault(h["source_directory"], []).append((h, el, xyz))
    assert sum(map(len, targets.values())) == len(audited) + 1
    predictions = {}
    for path in (PANEL / "grace_run/evaluation.jsonl", PANEL / "grace_run/secondary/secondary_inputs.jsonl"):
        with path.open() as f:
            for r in map(json.loads, f):
                predictions[r["config_id"]] = np.array(r["forces_eV_A"])
    model_inputs = {h["config_id"]: (h, el, xyz)
                    for path in (PANEL / "refs/evaluation_dft.extxyz", PANEL / "secondary/secondary_inputs.extxyz")
                    for h,el,xyz in frames(path, positions_only=True)}
    records = []
    statuses = Counter()
    headers = set()
    dirs = set()
    for ch, ce, cx in frames(OLD / "fast_dataset_log.extxyz.gz"):
        key = ch["domain"] + "/" + ch["source"]
        dirs.add(key)
        headers.add(tuple(sorted(ch)))
        statuses[states[key]] += 1
        for h, el, xyz in targets.get(key, ()):
            perm = matched_indices((h, el, xyz), (ch, ce, cx))
            if perm is None:
                continue
            of, df = cx[perm, 3:], xyz[:, 3:]
            s = matrix(ch, "stress") - matrix(h, "stress")
            result = dict(config_id=h["config_id"], source=key, geometry_sha256=h["geometry_sha256"],
                          step0=int(ch["step"]), october_status=states[key], natoms=len(el),
                          oct_minus_Dec_sigma0_meV_atom=1000*(float(ch["energy"])-float(h["E_sigma0_eV"]))/len(el),
                          oct_minus_Dec_TOTEN_meV_atom=1000*(float(ch["energy"])-float(h["energy"]))/len(el),
                          F_oct_vs_Dec_component_rmse=float(np.mean((of-df)**2)**0.5),
                          stress_maxabs_GPa=float(np.max(np.abs(s))*CONVERSION))
            order = matched_indices((h,el,xyz),model_inputs[h["config_id"]])
            assert order is not None
            gf = predictions[h["config_id"]][order]
            assert gf.shape == df.shape
            result.update(F_oct_vs_GRACE_component_rmse=float(np.mean((of-gf)**2)**0.5),
                          F_oct_vs_Dec_plus_GRACE_component_rmse=float(np.mean((of-df-gf)**2)**0.5))
            records.append(result)
    assert len(records) == len({r["geometry_sha256"] for r in records}) == len(audited) + 1
    def summary(items):
        out = {"frames": len(items)}
        for key in ("F_oct_vs_Dec_component_rmse", "F_oct_vs_GRACE_component_rmse",
                    "F_oct_vs_Dec_plus_GRACE_component_rmse", "oct_minus_Dec_TOTEN_meV_atom",
                    "oct_minus_Dec_sigma0_meV_atom", "stress_maxabs_GPa"):
            subset = [r for r in items if key in r]
            x = np.array([r[key] for r in subset])
            if not len(x):
                continue
            out[key] = dict(n=len(x), median=float(np.median(x)), min=float(x.min()), max=float(x.max()))
            if key.startswith("F_"):
                out[key]["pooled_atom_component_rmse"] = float(np.average(
                    x**2, weights=[r["natoms"] for r in subset])**0.5)
        return out
    doc = {"strict_ternary_october_frames": dict(statuses), "strict_ternary_october_directories": len(dirs),
           "strict_ternary_october_header_fields": sorted(headers), "units_forces": "eV/angstrom",
           "summary": {status: summary([r for r in records if status == "all" or r["october_status"] == status])
                       for status in ("all", "DONE", "PARTIAL")},
           "same_geometry": records, "source_sha256": {}}
    for p in (OLD / "fast_dataset_log.extxyz.gz", OLD / "fast_dataset_collector.py",
              OLD / "dft_analysis_step2.csv", OLD / "overlap_vs_primary.csv", HERE / "accepted_sqs/holdout.extxyz",
              PANEL / "grace_run/evaluation.jsonl", PANEL / "grace_run/secondary/secondary_inputs.jsonl"):
        doc["source_sha256"][str(p.relative_to(STUDY)).replace(chr(92), "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
    (HERE / "same_geometry.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(doc["summary"], indent=2))


if __name__ == "__main__":
    main()
