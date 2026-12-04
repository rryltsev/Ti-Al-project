"""Retrospective Liu et al. force-uncertainty test on the frozen December panels."""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
PANEL = OUT.parent
sys.path.insert(0, str(PANEL))
import score_panel as prior

PAIR_NAMES = {(0, 1): "Air+C", (0, 2): "Air+G", (1, 2): "C+G"}
METHODS = ("U1", "U0", "U2", *PAIR_NAMES.values())
REFS = {
    "primary": ("refs/evaluation_dft.extxyz", 310),
    "secondary": ("secondary/secondary_refs.extxyz", 40),
    "october_si6": ("refs/legacy_fast_202610/six_geometry_matched.extxyz", 6),
}
RECEIPTS = ("results/provenance.json", "secondary/results/provenance.json", "si34_posthoc/provenance.json")


def load_inputs():
    meta, cohorts = prior.catalog()
    extra = prior.csv_rows(PANEL / "secondary/secondary_manifest.csv")
    assert not set(meta).intersection(r["config_id"] for r in extra)
    meta.update({r["config_id"]: r for r in extra})
    paths = {m: {} for m in prior.MODELS}
    digests = {}
    for filename in RECEIPTS:
        receipt = json.loads((PANEL / filename).read_text(encoding="utf-8"))
        for group, entries in {**receipt["inputs"], "support": receipt["supporting_inputs"]}.items():
            for archived, expected in entries.items():
                relative = archived.replace("\\", "/").split("fm_pair_panel/")[-1]
                if relative not in digests:
                    digests[relative] = prior.digest(PANEL / relative)
                if digests[relative] != expected:
                    raise ValueError(f"SHA-256 mismatch: {relative}")
                if group in paths:
                    paths[group][relative] = PANEL / relative
    predictions = [prior.read_predictions(list(files.values()), meta) for files in paths.values()]
    assert all(set(p) == set(meta) for p in predictions) and len(meta) == 360
    assert len({m["geometry_sha256"] for m in meta.values()}) == len(meta)
    refs, sources = {}, {}
    for source, (path, count) in REFS.items():
        forces = {key: np.asarray(f) for key, (_, f, _) in prior.reference_frames(PANEL / path, count).items()}
        assert not refs.keys() & forces.keys()
        refs.update(forces)
        sources.update(dict.fromkeys(forces, source))
    assert len(refs) == 356 and refs.keys() <= meta.keys()
    for cohort, k in (("TiAlZr_legacy36", 8), ("TiAlSi_new4", 2)):
        cohorts[cohort] = ([r["config_id"] for r in extra if r["cohort"] == cohort], k)
    cohorts["TiAlZr_legacy_DONE21"] = (
        [r["config_id"] for r in extra if r["cohort"] == "TiAlZr_legacy36" and r["source_state"] == "DONE"], 4)
    quaternary = [key for key, row in meta.items() if all(int(row["n" + s]) for s in prior.ELEMENTS)]
    cohorts["quaternary16"] = ([key for key in quaternary if key in refs], 4)
    cohorts["quaternary20"] = (quaternary, 4)
    cohorts["quaternary_liquid4"] = ([key for key in quaternary if meta[key]["domain"] == "liquid"], 1)
    assert len(quaternary) == 20 and len(cohorts["quaternary16"][0]) == 16
    return meta, cohorts, predictions, refs, sources, digests


def frame_scores(forces, reference, weights):
    # axes: model, atom, Cartesian component. Each model may peak on a different atom.
    mean = forces.mean(axis=0)
    weighted_mean = np.average(forces, axis=0, weights=weights)
    peaks = np.linalg.norm(forces - mean, axis=2).max(axis=1)
    weighted_peaks = np.linalg.norm(forces - weighted_mean, axis=2).max(axis=1)
    scores = dict(U1=np.sqrt(weights @ peaks**2),
                  U0=np.sqrt(np.mean(peaks**2)),
                  U2=np.sqrt(weights @ weighted_peaks**2))
    for (a, b), name in PAIR_NAMES.items():
        scores[name] = np.linalg.norm(forces[a] - forces[b], axis=1).max() / np.sqrt(3)
    for name, prediction in (("compact", forces[1]), ("mean", mean)):
        peak = sse = atom = None
        if reference is not None:
            assert reference.shape == prediction.shape and np.isfinite(reference).all()
            diff = prediction - reference
            atom_norms = np.linalg.norm(diff, axis=1)
            atom = int(atom_norms.argmax())
            peak = atom_norms[atom]
            sse = (diff**2).sum()
        scores[name + "_error"] = peak
        scores[name + "_sse"] = sse
        scores[name + "_worst_atom0"] = atom
    # Signed projections reveal shared bias at the atom with the largest mean error.
    projections = [None] * len(forces)
    if reference is not None and scores["mean_error"] > 0:
        site = scores["mean_worst_atom0"]
        direction = (mean[site] - reference[site]) / scores["mean_error"]
        projections = (forces[:, site] - reference[site]) @ direction
    for model, value in zip(prior.MODELS, projections):
        scores[model + "_projection_at_mean_worst_atom"] = value
    return scores


def midranks(values):
    # Average ranks for ties. The lexical tiebreak applies only to selection.
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def spearman(rows, method, target):
    x = midranks([r[method] for r in rows])
    y = midranks([r[target + "_error"] for r in rows])
    if len(rows) < 2 or x.max() == x.min() or y.max() == y.min():
        return None
    return np.corrcoef(x, y)[0, 1]


def hit_bounds(k, taken, truth, unknown):
    selected_unknown = len(taken & unknown)
    low, high = [], []
    for j in range(max(0, k - len(truth)), min(k, len(unknown)) + 1):
        fixed = len(taken.intersection(truth[:k-j]))
        low.append(fixed + max(0, j - len(unknown) + selected_unknown))
        high.append(fixed + min(j, selected_unknown))
    return min(low), max(high)


def archived_selections():
    old = {}
    for filename in ("results/selection.csv", "secondary/results/selection.csv"):
        for row in prior.csv_rows(PANEL / filename):
            for (a, b), short in PAIR_NAMES.items():
                if row["pair"] == "+".join(prior.MODELS[j] for j in (a, b)):
                    key = (row["cohort"], short, row["method"])
                    selected = old.setdefault(key, set())
                    if int(row["selected"]):
                        selected.add(row["config_id"])
                    break
    return old


def evaluate(frames, cohorts):
    old = archived_selections()
    summary, ranks, thresholds = [], [], []
    for cohort, (keys, k) in cohorts.items():
        known = [key for key in keys if frames[key]["mean_error"] is not None]
        unknown = set(keys) - set(known)
        ordered = {m: sorted(keys, key=lambda key: (-frames[key][m], key)) for m in METHODS}
        selected = {m: set(order[:k]) for m, order in ordered.items()}
        for m in PAIR_NAMES.values():
            if (cohort, m, "top_max") in old:
                assert selected[m] == old[cohort, m, "top_max"]
                selected[m + " mixed"] = old[cohort, m, "mixed"]
        order_ranks = {m: {key: i for i, key in enumerate(order, 1)} for m, order in ordered.items()}
        for target in ("compact", "mean"):
            field = target + "_error"
            truth = sorted(known, key=lambda key: (-frames[key][field], key))
            order_ranks[target + "_among_known"] = {key: i for i, key in enumerate(truth, 1)}
            for method, taken in selected.items():
                assert len(taken) == k
                lower, upper = hit_bounds(k, taken, truth, unknown)
                summary.append(dict(cohort=cohort, method=method, target=target, N=len(keys), k=k,
                                    labelled=len(known), selected_unlabelled=len(taken & unknown),
                                    hits=None if unknown else lower, lower_hits=lower, upper_hits=upper,
                                    random_expected_hits=k*k/len(keys),
                                    overlap_with_U1=len(taken & selected["U1"]),
                                    spearman_known=spearman([frames[key] for key in known], method, target)
                                    if method in METHODS else None))
            for cutoff in (0.3, 1.0, float("inf")):
                retained = [frames[key] for key in known if frames[key]["U1"] <= cutoff]
                sse = sum(r[target + "_sse"] for r in retained)
                components = 3 * sum(r["n_atoms"] for r in retained)
                ratios = [r[field] / r["U1"] for r in retained if r["U1"] > 0]
                thresholds.append(dict(cohort=cohort, target=target, cutoff=cutoff, labelled=len(known),
                                       labelled_retained=len(retained),
                                       component_RMSE_retained=np.sqrt(sse/components) if components else None,
                                       count_error_above_U1=sum(r[field] > r["U1"] for r in retained),
                                       median_error_to_positive_U1=np.median(ratios) if ratios else None,
                                       max_error_retained=max((r[field] for r in retained), default=None)))
        for key in ordered["U1"]:
            ranks.append(dict(cohort=cohort, config_id=key, k=k, **{m: rank.get(key) for m, rank in order_ranks.items()}))
    return summary, ranks, thresholds


def main():
    from calibration import calibration

    meta, cohorts, predictions, refs, sources, digests = load_inputs()
    rmse, calibration_info = calibration()
    weights = 1 / np.asarray(rmse, dtype=float)
    assert weights.shape == (3,) and np.isfinite(weights).all() and (weights > 0).all()
    weights /= weights.sum()
    groups = set(calibration_info["parent_groups"])
    directories = set(calibration_info["source_directories"])
    separate = {key for key, row in meta.items()
                if row["parent_group"] not in groups and row["source_directory"] not in directories}
    assert all(key in separate for key, row in meta.items() if int(row["nSi"]) or int(row["nZr"]))
    strict = [key for key in cohorts["all_DFT"][0] if key in separate]
    cohorts["primary_disjoint_parents"] = (strict, (len(strict) + 4) // 5)
    frames = {}
    for key, m in meta.items():
        forces = np.stack([p[key][1] for p in predictions])
        frames[key] = dict(config_id=key, composition=m["composition"], domain=m["domain"],
                           parent_group=m["parent_group"], geometry_sha256=m["geometry_sha256"],
                           source=sources.get(key, "unlabelled"), n_atoms=forces.shape[1],
                           separate_calibration_parent=int(key in separate),
                           **frame_scores(forces, refs.get(key), weights))
    summary, ranks, thresholds = evaluate(frames, cohorts)
    prior.write_csv(OUT / "frames.csv", list(frames.values()))
    prior.write_csv(OUT / "selection.csv", summary)
    prior.write_csv(OUT / "ranks.csv", ranks)
    prior.write_csv(OUT / "thresholds.csv", thresholds)
    receipts = ("dpa4_run/acceptance.json", "dpa4c_run/acceptance.json",
                "dpa4c_run/secondary/acceptance.json", "dpa4c_run/extra_si/acceptance.json",
                "grace_run/collected.json", "grace_run/secondary/collected.json")
    receipt_data = {name: json.loads((PANEL / name).read_text(encoding="utf-8")) for name in receipts}
    model_files = {}
    for name, data in receipt_data.items():
        if name.startswith("grace_run"):
            model_files[name] = data.get("result", data).get("model_sha256")
        else:
            assert data["passed"]
            model_files[name] = {k: v for k, v in data.items() if k in (
                "source_sha256", "model_sha256", "checkpoint_sha256", "export_sha256")}
    for name in (*receipts, *RECEIPTS, "results/selection.csv", "secondary/results/selection.csv"):
        digests[name] = prior.digest(PANEL / name)
    record = dict(models=prior.MODELS, model_sha256=model_files, calibration=calibration_info,
                  calibration_component_RMSE_eV_A=rmse.tolist(), weights=weights.tolist(),
                  input_sha256=digests, numpy_version=np.__version__,
                  code_sha256={name: prior.digest(OUT / name) for name in ("compare.py", "calibration.py")})
    (OUT / "provenance.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
