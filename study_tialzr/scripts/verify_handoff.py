"""Verify a Ti-Al-Zr checkout offline using only the Python standard library."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys


def check_hash(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def reference_frames(path, expected_count):
    frames = {}
    with path.open(encoding="utf-8") as stream:
        for size in stream:
            n = int(size)
            header = dict(x.split("=", 1) for x in shlex.split(next(stream)) if "=" in x)
            if header["Properties"] != "species:S:1:pos:R:3:forces:R:3":
                raise ValueError(f"Unexpected extxyz columns in {path}")
            key = header["config_id"]
            if key in frames or n <= 0:
                raise ValueError(f"Duplicate ID or empty frame: {key}")
            stress = [float(x) for x in header["stress"].split()]
            if len(stress) != 9:
                raise ValueError(f"Invalid stress tensor: {key}")
            voigt = [stress[i] for i in (0, 4, 8, 5, 2, 1)]
            forces = []
            for _ in range(n):
                atom = next(stream).split()
                if len(atom) != 7:
                    raise ValueError(f"Invalid atom line: {key}")
                forces.append(tuple(map(float, atom[4:7])))
            frames[key] = (float(header["energy"]), forces, voigt)
    if len(frames) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} unique frames, found {len(frames)}")
    return frames


def score_file(path, family, frames):
    opener = gzip.open if path.suffix == ".gz" else open
    keys = ("energy", "forces", "stress") if family == "GRACE" else ("energy_eV", "forces_eV_A", "stress_eV_A3")
    seen = set()
    energy_sse = force_sse = stress_sse = 0.0
    total_atoms = 0
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["config_id"]
            if key in seen or key not in frames:
                raise ValueError(f"{path}: duplicate or unexpected config_id {key}")
            seen.add(key)
            ref_energy, ref_forces, ref_stress = frames[key]
            energy, forces, stress = (row[name] for name in keys)
            n = len(ref_forces)
            if len(forces) != n or any(len(v) != 3 for v in forces) or len(stress) != 6:
                raise ValueError(f"{path}: incompatible forces or stress for {key}")
            total_atoms += n
            energy_sse += (1000 * (energy - ref_energy) / n) ** 2
            force_sse += sum((x - y) ** 2 for v, ref in zip(forces, ref_forces) for x, y in zip(v, ref))
            stress_sse += sum((x - y) ** 2 for x, y in zip(stress, ref_stress))
    if seen != frames.keys():
        raise ValueError(f"{path}: missing {len(frames.keys() - seen)} test IDs")
    # ASE 2014 CODATA conversion used for the published comparison.
    return {"E_raw_RMSE_meV_atom": math.sqrt(energy_sse / len(seen)),
            "F_RMSE_eV_A": math.sqrt(force_sse / (3 * total_atoms)),
            "S_RMSE_GPa": 160.21766208 * math.sqrt(stress_sse / (6 * len(seen)))}


def verify(study, require_grace):
    data = study / "data"
    checks = json.loads((data / "checks.json").read_text(encoding="utf-8"))
    for name, digest in checks["sha256"].items():
        check_hash(data / name, digest)
    print(f'Dataset: {len(checks["sha256"])} SHA-256 digests matched')
    manifest = json.loads((study / "checkpoints/cluster_manifest.json").read_text(encoding="utf-8"))["artifacts"]
    for name in ("DPA4_finetuned_native", "DPA4_finetuned_optimizer", "DPA4_finetuned_triton2", "DPA4_training_config"):
        entry = manifest[name]
        check_hash(study.parent / entry["repository_path"], entry["sha256"])
    for model in ("pretrained", "finetuned"):
        entry = manifest[f"DPA4_{model}_triton2"]
        receipt = json.loads((study.parent / entry["acceptance_record"]).read_text(encoding="utf-8"))
        if not (receipt["passed"] and receipt["freeze_triton_level"] == 2 and receipt["model_sha256"] == entry["sha256"]):
            raise ValueError(f"DPA4 {model}: missing or inconsistent Triton2 acceptance")
    print("DPA4: native weights, optimizer checkpoint, frozen Triton2, input and both acceptance records matched")
    entry = manifest["GRACE_finetuned_bundle"]
    bundle = study.parent / entry["repository_local_destination"]
    if bundle.is_file() or require_grace:
        check_hash(bundle, entry["sha256"])
        print("GRACE: native checkpoint and SavedModel bundle SHA-256 matched")
    else:
        print("GRACE bundle is a separate Release asset; use --require-grace after downloading it")

    with (study / "analysis/prediction_scores/scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        published = {(r["family"], r["model"], r["split"]): r for r in csv.DictReader(stream)
                     if r["group_type"] == "cohort" and r["group"] == "all"}
    for split, expected in (("test", 91), ("legacy_test", 49)):
        frames = reference_frames(data / (split + ".extxyz"), expected)
        for family in ("GRACE", "DPA4"):
            for model in ("pretrained", "finetuned"):
                if family == "GRACE":
                    source = study / "grace/results/predictions" / model / (split + ".jsonl.gz")
                else:
                    run = "21035122/results" if split == "test" else "21035472"
                    source = study / "dpa4/collected" / run / f"{model}-{split}.jsonl"
                scores = score_file(source, family, frames)
                row = published[family, model, split]
                if int(row["n_frames"]) != expected:
                    raise ValueError(f"Published frame count differs for {family}/{model}/{split}")
                for key, value in scores.items():
                    if not math.isclose(value, float(row[key]), rel_tol=1e-7, abs_tol=1e-9):
                        raise ValueError(f"{family}/{model}/{split} {key}: calculated {value}, published {row[key]}")
                print(f"{family} {model} {split}: {expected} IDs and E/F/stress RMSE matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-grace", action="store_true", help="also require the downloaded GRACE release bundle")
    args = parser.parse_args()
    try:
        verify(Path(__file__).resolve().parents[1], args.require_grace)
    except (OSError, ValueError, KeyError, StopIteration) as error:
        sys.exit(f"Handoff verification failed: {error}")
