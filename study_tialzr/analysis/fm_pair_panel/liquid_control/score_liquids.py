"""Replay pair selection on the 24 historical Ti–Al liquid controls.

Usage: python score_liquids.py PATH_TO_MACE_SELECT_200_EXTXYZ
Requires ASE, NumPy and SciPy. The Ti–Al–Zr split and saved predictions are
resolved relative to this script. Running the script rewrites only its own
liquid_frames.csv and summary.json next to it.
"""
import argparse
import csv
import gzip
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from ase.io import iread
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[2]
MODELS = ("Neo", "GRACE", "MACE")
PAIRS = tuple(combinations(MODELS, 2))
MACE_DATA_SHA256 = "ac158d092418133cacfd9a1d056e1df35ab4bba6cdbbc33e510012453f39fb84"
EV_A3_TO_GPA = 160.21766208


def read_predictions(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    result = {row["config_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Repeated prediction ID in {path}")
    return result


def match_atoms(source, target):
    cell_error = float(np.max(np.abs(source.cell.array - target.cell.array)))
    if cell_error > 1e-7 or len(target) != len(source) or not (source.pbc.all() and target.pbc.all()):
        raise ValueError("Different periodic cells")
    source_frac = source.get_scaled_positions() % 1
    target_frac = target.get_scaled_positions() % 1
    _, perm = cKDTree(source_frac, boxsize=1.).query(target_frac)
    delta = target_frac - source_frac[perm]
    displacement = (delta - np.rint(delta)) @ target.cell.array
    position_error = float(np.max(np.linalg.norm(displacement, axis=1)))
    if (position_error > 1e-7 or len(np.unique(perm)) != len(target)
            or not np.array_equal(source.numbers[perm], target.numbers)):
        raise ValueError("Coordinate or species mismatch")
    return perm, position_error, cell_error


def site_max(delta):
    return float(np.sqrt(np.mean(delta**2, axis=1)).max())


def top(rows, field, budget):
    return [r["config_id"] for r in sorted(rows, key=lambda r: (-r[field], r["config_id"]))[:budget]]


def run(mace_path):
    dft_path = STUDY / "data/legacy_test.extxyz"
    provenance_path = STUDY / "data/legacy_test_manifest.csv"
    grace_path = STUDY / "grace/results/predictions/pretrained/legacy_test.jsonl.gz"
    neo_path = STUDY / "dpa4/collected/21035472/pretrained-legacy_test.jsonl"
    source_hashes = {
        path.relative_to(STUDY).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (dft_path, provenance_path, grace_path, neo_path, STUDY / "checkpoints/cluster_manifest.json")
    }
    if hashlib.sha256(mace_path.read_bytes()).hexdigest() != MACE_DATA_SHA256:
        raise ValueError("MACE source SHA-256 differs from the verified 200-frame export")
    mace = list(iread(str(mace_path), index=":"))
    neo = read_predictions(neo_path)
    grace = read_predictions(grace_path)
    with provenance_path.open(encoding="utf-8-sig", newline="") as stream:
        provenance = {r["config_id"]: r for r in csv.DictReader(stream) if r["domain"] == "legacy_liquid"}
    rows = []
    for dft in iread(str(dft_path), index=":"):
        if dft.info["domain"] != "legacy_liquid":
            continue
        key = dft.info["config_id"]
        index = int(provenance[key]["source_frame"])
        src = mace[index]
        perm, position_error, cell_error = match_atoms(src, dft)
        n, g = neo[key], grace[key]
        forces = {"MACE": src.get_forces()[perm], "Neo": np.array(n["forces_eV_A"]), "GRACE": np.array(g["forces"])}
        stress = {"MACE": src.get_stress(), "Neo": np.array(n["stress_eV_A3"]), "GRACE": np.array(g["stress"])}
        energy = {"MACE": src.get_potential_energy(), "Neo": n["energy_eV"], "GRACE": g["energy"]}
        ref_forces = dft.get_forces()
        ref_stress = dft.get_stress()
        np.testing.assert_allclose(g["reference_forces"], ref_forces, atol=1e-6, rtol=0)
        np.testing.assert_allclose(g["reference_stress"], ref_stress, atol=1e-6, rtol=0)
        if g["species"] != dft.get_chemical_symbols():
            raise ValueError(f"GRACE atomic order mismatch for {key}")
        row = dict(config_id=key, composition=provenance[key]["composition"], natoms=len(dft),
                   source_frame=index, source_member=provenance[key]["source_member"],
                   max_position_error_A=position_error, max_cell_component_error_A=cell_error)
        for model in MODELS:
            delta = forces[model] - ref_forces
            row[f"{model}_max_site_dft_error_eV_A"] = site_max(delta)
            row[f"{model}_force_rmse_eV_A"] = float(np.sqrt(np.mean(delta**2)))
            row[f"{model}_raw_signed_energy_error_meV_atom"] = float((energy[model] - dft.get_potential_energy()) * 1e3 / len(dft))
            row[f"{model}_stress_rmse_GPa"] = float(np.sqrt(np.mean((stress[model] - ref_stress)**2)) * EV_A3_TO_GPA)
        for left, right in PAIRS:
            row[f"{left}_{right}_max_site_disagreement_eV_A"] = site_max(forces[left] - forces[right])
        rows.append(row)
    if len(rows) != 24 or {r["config_id"] for r in rows} != set(provenance):
        raise ValueError("Unexpected liquid controls")
    summary = {
        "cohort": "24 historical legacy_test liquid cells in the Ti-Al system (including elemental endpoints)",
        "role": "Retrospective diagnostic on a historically exposed external PBE test. No training or threshold selection.",
        "pretrained_models": {"Neo": "DPA4-Neo-OMat24-v20260805", "GRACE": "GRACE-2L-OMAT-large-ft-AM",
                              "MACE": "Archived liquid MACE predictions. Adjacent ase_md.py names mace-mpa-0-medium.model; original checkpoint hash and job association unverified."},
        "mace_source_file": mace_path.name, "mace_source_sha256": MACE_DATA_SHA256,
        "other_source_sha256_relative_to_study_tialzr": source_hashes,
        "scores": "Both pair disagreement and per-model DFT error are the largest atomic Cartesian component RMS, eV/Angstrom.",
        "cell_geometry": "source_frame from legacy_test_manifest.csv, species-preserving periodic position match before force comparison",
        "max_position_error_A": max(r["max_position_error_A"] for r in rows),
        "error_summary": {}, "budgets": {},
    }
    for model in MODELS:
        summary["error_summary"][model] = {
            "force_component_rmse_eV_A": float(np.sqrt(np.average([r[f"{model}_force_rmse_eV_A"]**2 for r in rows], weights=[r["natoms"] for r in rows]))),
            "raw_energy_mae_meV_atom": float(np.mean([abs(r[f"{model}_raw_signed_energy_error_meV_atom"]) for r in rows])),
            "stress_component_rmse_GPa": float(np.sqrt(np.mean([r[f"{model}_stress_rmse_GPa"]**2 for r in rows]))),
        }
    for budget in (5, 6):
        pairs = {}
        for left, right in PAIRS:
            name = f"{left}_{right}"
            pick = top(rows, f"{name}_max_site_disagreement_eV_A", budget)
            pairs[name] = {
                "selected": pick,
                "hits_among_top_dft_errors": {
                    model: len(set(pick) & set(top(rows, f"{model}_max_site_dft_error_eV_A", budget)))
                    for model in MODELS
                },
            }
            for r in rows:
                r[f"{name}_selected_B{budget}"] = int(r["config_id"] in pick)
        summary["budgets"][budget] = {"random_expected_hits": budget**2 / len(rows), "pairs": pairs}
    with (HERE / "liquid_frames.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mace_source", type=Path)
    run(parser.parse_args().mace_source)
