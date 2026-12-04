"""Estimate one force-component RMSE per frozen base model on historical validation."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import numpy as np

PANEL = Path(__file__).resolve().parents[1]
STUDY = PANEL.parents[1]
sys.path.insert(0, str(PANEL))
import score_panel as panel


def calibration():
    """Return RMSEs (Air, C-Air, GRACE) in eV/Å and the exact calibration membership."""
    data = STUDY / "data"
    membership = data / "membership.csv"
    labels = data / "validation.extxyz"
    checks_path = data / "checks.json"
    protocol_path = STUDY / "joint_ft/pilot_tests/dft/protocol.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8"))["sha256"]
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected = {membership: checks[membership.name], labels: checks[labels.name]}
    if expected[labels] != protocol["labels_sha256"]["validation"]:
        raise ValueError("Historical manifests disagree on the validation labels")
    models = panel.MODELS
    parts = {m: [] for m in models}
    for row in protocol["prediction_files"]:
        model = row["family"]
        if model in parts and row["model"] == "pretrained" and row["split"] == "validation":
            path = STUDY / row["path"]
            expected[path] = row["sha256"]
            parts[model].append(path)
    for path, sha in expected.items():
        if panel.digest(path) != sha:
            raise ValueError(f"Historical SHA-256 mismatch for {path}")

    meta, _ = panel.catalog()
    secondary = PANEL / "secondary/secondary_manifest.csv"
    evaluation = [*meta.values(), *panel.csv_rows(secondary)]
    geometry = {r["geometry_sha256"] for r in evaluation}
    protected = [r for r in evaluation if int(r["nZr"]) or int(r["nSi"])]
    protected_groups = {r["parent_group"] for r in protected}
    protected_dirs = {r["source_directory"] for r in protected}
    # Historical membership uses a broad host ('gamma_TiAl'). Each of its
    # validation directories also has a more specific family in the panel audit.
    group_for_dir = {}
    for row in evaluation:
        directory, group = row["source_directory"], row["parent_group"]
        if group_for_dir.setdefault(directory, group) != group:
            raise ValueError(f"Conflicting panel parent groups for {directory}")
    validation = [r for r in panel.csv_rows(membership)
                  if r["split"] == "validation" and r["selected"] == "1"]
    distinct = [r for r in validation if r["geom"] not in geometry]
    kept = [r for r in distinct if r["parent"] not in protected_dirs
            and group_for_dir[r["parent"]] not in protected_groups]
    if not kept:
        raise ValueError("No validation frames remain after exclusions")
    ids = [r["id"] for r in kept]
    refs = {k: np.asarray(v[1]) for k, v in panel.reference_frames(labels, len(validation)).items()}
    if set(refs) != {r["id"] for r in validation} or len(set(ids)) != len(ids):
        raise ValueError("Pilot membership and validation reference IDs disagree")
    n_components = sum(refs[k].size for k in ids)
    repeated_ids = {r["id"] for r in validation if r["geom"] in geometry}
    primary_files = dict(zip(models, (PANEL / "dpa4_run/predictions.jsonl",
                                      PANEL / "dpa4c_run/predictions.jsonl",
                                      PANEL / "grace_run/evaluation.jsonl")))
    overlap_differences = {}
    rmse = []
    for model in models:
        predicted = {}
        for path in parts[model]:
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt", encoding="utf-8") as handle:
                for record in map(json.loads, handle):
                    key = record["config_id"]
                    if key in predicted or key not in refs:
                        raise ValueError(f"Duplicate or unexpected {model} prediction for {key}")
                    if model == "GRACE":
                        np.testing.assert_allclose(record["reference_forces"], refs[key],
                                                   rtol=0, atol=1e-5)
                    forces = np.asarray(record["forces" if model == "GRACE" else "forces_eV_A"])
                    if forces.shape != refs[key].shape or not np.isfinite(forces).all():
                        raise ValueError(f"Invalid force array for {model} at {key}")
                    predicted[key] = forces
        if predicted.keys() != refs.keys():
            raise ValueError(f"Incomplete validation predictions for {model}")
        primary = panel.read_predictions([primary_files[model]], meta)
        if primary.keys() & predicted.keys() != repeated_ids:
            raise ValueError("Validation/panel ID overlap disagrees with geometry hashes")
        overlap_differences[model] = max(
            float(np.abs(primary[k][1] - predicted[k]).max()) for k in repeated_ids)
        sse = sum(np.square(predicted[k] - refs[k]).sum() for k in ids)
        rmse.append(float(np.sqrt(sse / n_components)))

    air_path = STUDY / "joint_ft/pilot_tests/air/collected/pretrained-warmup.json"
    compact_path = STUDY / "joint_ft/dpa4c_air/collected/results/pretrained-acceptance.json"
    compact_receipt = STUDY / "joint_ft/pilot_tests/cair/collected/pretrained-receipt.json"
    grace_path = STUDY / "checkpoints/cluster_manifest.json"
    records = [json.loads(path.read_text(encoding="utf-8")) for path in (air_path, compact_path)]
    compact_run = json.loads(compact_receipt.read_text(encoding="utf-8"))
    if (compact_run["acceptance_sha256"] != panel.digest(compact_path)
            or compact_run["model_sha256"] != records[1]["model_sha256"]):
        raise ValueError("C-Air validation receipt disagrees with its export acceptance record")
    model_hashes = {m: {"checkpoint": rec["source_sha256"], "export_pt2": rec["model_sha256"]}
                    for m, rec in zip(models[:2], records)}
    native = json.loads(grace_path.read_text(encoding="utf-8"))["artifacts"]["GRACE_pretrained_native"]
    model_hashes["GRACE"] = {name: entry["sha256"] for name, entry in native["files"].items()}
    other_inputs = [checks_path, protocol_path, PANEL / "evaluation_manifest.csv",
                    PANEL / "si/evaluation_mapping24.csv", PANEL / "si/panel.csv", secondary,
                    air_path, compact_path, compact_receipt, grace_path, *primary_files.values()]
    sources = {p.relative_to(STUDY).as_posix(): sha for p, sha in expected.items()}
    sources.update({p.relative_to(STUDY).as_posix(): panel.digest(p) for p in other_inputs})
    provenance = {
        "split": "historical pilot validation",
        "filters": [
            "Remove geometry hashes present anywhere in the 360 evaluation inputs.",
            "Remove source directories and parent groups of every Si- or Zr-bearing input.",
        ],
        "validation_frames": len(validation),
        "removed_identical_geometry": len(validation) - len(distinct),
        "removed_protected_directory_or_parent_group": len(distinct) - len(kept),
        "frames": len(ids),
        "atoms": n_components // 3,
        "force_components": n_components,
        "models": list(models),
        "archival_calibration_model_sha256": model_hashes,
        "calibration_vs_panel_on_excluded_identical_geometry": {
            "ids": sorted(repeated_ids),
            "max_abs_force_component_difference_eV_A": overlap_differences,
        },
        "rmse_eV_A": rmse,
        "parent_groups": sorted({group_for_dir[r["parent"]] for r in kept}),
        "source_directories": sorted({r["parent"] for r in kept}),
        "config_ids": ids,
        "geometry_sha256_by_id": {r["id"]: r["geom"] for r in kept},
        "domain_counts": dict(Counter(r["domain"] for r in kept)),
        "atom_counts": {el: sum(int(r["n" + el]) for r in kept) for el in ("Ti", "Al", "Zr")},
        "input_sha256_relative_to_study": sources,
    }
    return np.asarray(rmse), provenance
