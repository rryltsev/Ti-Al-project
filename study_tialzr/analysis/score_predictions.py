"""Compare GRACE and DPA frame predictions to the same frozen ASE data.

  python score_predictions.py --run GRACE grace/results --run DPA4 dpa4/results --out scores
  python score_predictions.py --pred GRACE pretrained train "predictions/pretrained/train-*.jsonl.gz" --out scores

Relative CLI paths are relative to the current working directory. Each supplied split
must be complete. OLS is available only for model variants with full train predictions.
"""

import argparse
import csv
import glob
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from ase import units
from ase.io import iread


ELEMENTS = ("Ti", "Al", "Zr")
SPLITS = ("train", "validation", "test", "legacy_test")
LEGACY = {"legacy_liquid": "liquid", "legacy_alpha_Ti": "hcp",
          "legacy_beta_Ti": "bcc", "legacy_gamma_TiAl": "gamma"}
HOST = {"Al": "fcc_Al", "Al2Ti": "C11b_Al2Ti", "Al3Ti": "D022_Al3Ti"}
CONTROL = {"alpha_Ti": "hcp", "beta_Ti": "bcc", "gamma_TiAl": "gamma"}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference_frames(path):
    frames = {}
    for atoms in iread(path, format="extxyz"):
        info = atoms.info
        cid = str(info["config_id"])
        symbols = np.array(atoms.get_chemical_symbols())
        counts = np.array([(symbols == element).sum() for element in ELEMENTS])
        if cid in frames or len(atoms) != counts.sum():
            raise ValueError(f"{path}: duplicate ID or unexpected element in {cid}")
        domain = str(info["domain"])
        host = str(info.get("topology", domain))
        host = HOST.get(host, host)
        parent = str(info["parent_group"])
        source = str(info.get("source_directory", parent))
        cohorts = ["all"]
        if all(counts):
            cohorts.append("strict_ternary")
        if domain in LEGACY:
            cohorts.extend(["legacy_49", "legacy_" + LEGACY[domain]])
        elif host in CONTROL and not counts[2]:
            cohorts.append("stage_control_" + CONTROL[host])
        elif domain == "liquid" and not counts[2]:
            cohorts.append("stage_control_liquid")
        frames[cid] = dict(symbols=symbols, counts=counts, domain=domain, host=host,
                           parent=parent, source=source, cohorts=cohorts, id=cid,
                           energy=atoms.get_potential_energy(),
                           forces=atoms.get_forces(apply_constraint=False),
                           stress=atoms.get_stress(apply_constraint=False))
        if not all(np.isfinite(frames[cid][key]).all() for key in ("energy", "forces", "stress")):
            raise ValueError(f"{path}: nonfinite DFT label in {cid}")
    if not frames:
        raise ValueError(f"No frames in {path}")
    return frames


def discover(family, root):
    """Resolve the exact filenames written by the GRACE and DPA eval scripts."""
    root = Path(root)
    prediction_dir = root / "predictions" if (root / "predictions").is_dir() else root
    selection = root / "selection.json"
    if not selection.exists():
        selection = prediction_dir.parent / "selection.json"
    selected = json.loads(selection.read_text()).get("best_finetuned") if selection.exists() else None
    result = []
    for model in ("pretrained", "finetuned"):
        for split in SPLITS:
            paths = []
            for suffix in (".jsonl", ".jsonl.gz"):
                folder = prediction_dir / model
                paths.extend(folder.glob(split + suffix))
                paths.extend(folder.glob(split + "-[0-9]*" + suffix))
                paths.extend(prediction_dir.glob(model + "-" + split + suffix))
            if not paths and model == "finetuned" and selected:
                candidate = prediction_dir / selected
                for suffix in (".jsonl", ".jsonl.gz"):
                    paths.extend(candidate.glob(split + suffix))
                    paths.extend(candidate.glob(split + "-[0-9]*" + suffix))
            result.extend((family, model, split, str(path)) for path in sorted(paths))
    if not result:
        raise ValueError(f"No completed prediction files under {root}")
    return result


def array(value, shape, label):
    data = np.asarray(value, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"{label}: expected finite array of shape {shape}, received {data.shape}")
    return data


def residuals(rows, paths):
    result = {}
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, 1):
                record = json.loads(line)
                cid = str(record["config_id"])
                if cid not in rows or cid in result:
                    raise ValueError(f"{path}:{line_number}: unexpected or duplicate {cid}")
                ref = rows[cid]
                n = len(ref["symbols"])
                if "energy_eV" in record:
                    keys = ("energy_eV", "forces_eV_A", "stress_eV_A3")
                else:
                    keys = ("energy", "forces", "stress")
                    if record["species"] != ref["symbols"].tolist():
                        raise ValueError(f"{cid}: species/atom order differs from extxyz")
                    for key in keys:
                        actual = array(record["reference_" + key], np.shape(ref[key]), cid)
                        if not np.allclose(actual, ref[key], rtol=0, atol=1e-8):
                            raise ValueError(f"{cid}: serialized reference {key} differs from extxyz")
                energy, force, stress = [array(record[key], shape, cid)
                                         for key, shape in zip(keys, [(), (n, 3), (6,)])]
                force = force - ref["forces"]
                zr_force = force[ref["symbols"] == "Zr"]
                stress = (stress - ref["stress"]) / units.GPa
                result[cid] = dict(
                    E=(float(energy) - ref["energy"]) * 1000 / n,
                    F2=float(np.square(force).sum()), Fabs=float(np.abs(force).sum()),
                    ZrF2=float(np.square(zr_force).sum()), ZrFabs=float(np.abs(zr_force).sum()),
                    S2=float(np.square(stress).sum()), Sabs=float(np.abs(stress).sum()),
                )
    missing = set(rows) - set(result)
    if missing:
        raise ValueError(f"Missing {len(missing)} of {len(rows)} IDs; examples {sorted(missing)[:3]}")
    return result


def train_offsets(train, errors):
    counts = np.array([r["counts"] for r in train.values()])
    fractions = counts / counts.sum(axis=1, keepdims=True)
    y = [-errors[cid]["E"] / 1000 for cid in train]
    shifts, _, rank, sv = np.linalg.lstsq(fractions, y, rcond=None)
    info = dict(n_train=len(y), n_train_Zr=int((counts[:, 2] > 0).sum()),
                max_Zr_train_at_fraction=float(fractions[:, 2].max()), rank=int(rank),
                singular_values=sv.tolist())
    if rank < len(ELEMENTS):
        info["status"] = "training compositions rank-deficient"
        return None, info
    info.update(status="ok", condition_number=float(sv[0] / sv[-1]),
                add_eV_per_element_atom=dict(zip(ELEMENTS, shifts.tolist())))
    return shifts, info


def groups(refs):
    result = defaultdict(list)
    for cid, row in refs.items():
        for cohort in row["cohorts"]:
            result["cohort", cohort].append(cid)
        for key in ("domain", "host", "parent", "source"):
            result[key, row[key]].append(cid)
            if "strict_ternary" in row["cohorts"]:
                result["strict_ternary." + key, row[key]].append(cid)
    return result


def aggregate(ids, refs, errors):
    rows = [errors[cid] for cid in ids]
    counts = np.array([refs[cid]["counts"] for cid in ids])
    atoms = counts.sum(axis=1)
    zrs = counts[:, 2].sum()
    parents = defaultdict(list)
    for index, cid in enumerate(ids):
        parents[refs[cid]["parent"]].append(rows[index]["F2"] / (3 * atoms[index]))
    n = len(ids)
    result = dict(n_frames=n, n_atoms=int(atoms.sum()), n_Zr=int(zrs), n_parents=len(parents),
                  n_sources=len({refs[cid]["source"] for cid in ids}))
    for field, name in [("E", "E_raw"), ("E_shifted", "E_OLS")]:
        values = [r[field] for r in rows]
        for metric in ("bias", "MAE", "RMSE"):
            value = None
            if values[0] is not None:
                if metric == "bias":
                    value = np.mean(values)
                elif metric == "MAE":
                    value = np.mean(np.abs(values))
                else:
                    value = np.sqrt(np.mean(np.square(values)))
            result[f"{name}_{metric}_meV_atom"] = value
    for field, unit, size in [("F", "eV_A", 3 * atoms.sum()), ("ZrF", "eV_A", 3 * zrs),
                              ("S", "GPa", 6 * n)]:
        result[f"{field}_MAE_{unit}"] = sum(r[field + "abs"] for r in rows) / size if size else None
        result[f"{field}_RMSE_{unit}"] = np.sqrt(sum(r[field + "2"] for r in rows) / size) if size else None
    result["F_parent_balanced_RMSE_eV_A"] = np.sqrt(np.mean([np.mean(v) for v in parents.values()]))
    return result


PAIR_METRICS = ["E_raw_MAE_meV_atom", "E_OLS_MAE_meV_atom", "F_RMSE_eV_A",
                "F_parent_balanced_RMSE_eV_A", "ZrF_RMSE_eV_A", "S_RMSE_GPa"]


def paired_rows(family, model, split, refs, baseline, adapted):
    for (kind, cohort), ids in groups(refs).items():
        if kind != "cohort":
            continue
        parents = defaultdict(list)
        for cid in ids:
            parents[refs[cid]["parent"]].append(cid)
        buckets = defaultdict(list)
        for ids_in_parent in parents.values():
            before = aggregate(ids_in_parent, refs, baseline)
            after = aggregate(ids_in_parent, refs, adapted)
            for metric in PAIR_METRICS:
                if before[metric] is not None and after[metric] is not None:
                    buckets[metric].append((before[metric], after[metric]))
        for metric, pairs in buckets.items():
            pre, ft = np.array(pairs).T
            delta = ft - pre
            yield dict(family=family, model=model, split=split, cohort=cohort, metric=metric,
                       n_paired_parents=len(delta), n_improved=int((delta < 0).sum()),
                       pre_mean_parent=pre.mean(), ft_mean_parent=ft.mean(),
                       delta_mean_parent=delta.mean(), delta_median_parent=np.median(delta))


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--run", nargs=2, action="append", default=[], metavar=("FAMILY", "DIR"))
    parser.add_argument("--pred", nargs=4, action="append", default=[],
                        metavar=("FAMILY", "MODEL", "SPLIT", "PATH_OR_GLOB"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    batches = list(args.pred)
    for family, root in args.run:
        batches.extend(discover(family, root))
    if not batches:
        parser.error("Specify at least one --run or --pred")
    paths = defaultdict(list)
    for family, model, split, pattern in batches:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split}; expected one of {SPLITS}")
        hits = sorted(Path(p).resolve() for p in glob.glob(pattern))
        if not hits:
            raise ValueError(f"No files match {pattern}")
        paths[family, model, split].extend(hits)
    splits = sorted({split for _, _, split in paths})
    labels = {s: reference_frames(args.data_dir / (s + ".extxyz")) for s in splits}
    seen = set()
    for split in splits:
        if seen.intersection(labels[split]):
            raise ValueError(f"{split}: shared config_ids between supplied splits")
        seen.update(labels[split])
    errors = {key: residuals(labels[key[2]], files) for key, files in sorted(paths.items())}
    offsets = []
    scores = []
    frame_rows = []
    for family, model in sorted({key[:2] for key in paths}):
        train_key = family, model, "train"
        shift, info = (None, {"status": "train predictions absent"})
        if train_key in errors:
            shift, info = train_offsets(labels["train"], errors[train_key])
        offsets.append(dict(family=family, model=model, **info))
        for split in splits:
            key = family, model, split
            if key not in errors:
                continue
            refs = labels[split]
            error = errors[key]
            context = dict(family=family, model=model, split=split)
            for cid, r in refs.items():
                counts = r["counts"]
                e = error[cid]
                e["E_shifted"] = None if shift is None else e["E"] + 1000 * (counts @ shift) / sum(counts)
                metrics = aggregate([cid], refs, error)
                frame_rows.append(dict(**context, config_id=cid, parent=r["parent"], source=r["source"],
                                       host=r["host"], domain=r["domain"], n_Ti=counts[0], n_Al=counts[1],
                                       n_Zr=counts[2], E_raw_error_meV_atom=e["E"], E_OLS_error_meV_atom=e["E_shifted"],
                                       **{name: metrics[name] for name in ("F_RMSE_eV_A", "ZrF_RMSE_eV_A", "S_RMSE_GPa")}))
            for (kind, name), ids in groups(refs).items():
                scores.append(dict(**context, group_type=kind, group=name, **aggregate(ids, refs, error)))
    paired = []
    for (family, model, split), values in errors.items():
        baseline = errors.get((family, "pretrained", split))
        if model != "pretrained" and baseline is not None:
            paired.extend(paired_rows(family, model, split, labels[split], baseline, values))
    protocol = {
        "labels_sha256": {s: file_hash(args.data_dir / (s + ".extxyz")) for s in splits},
        "prediction_files": [dict(family=f, model=m, split=s, path=str(p), sha256=file_hash(p))
                             for (f, m, s), files in paths.items() for p in files],
        "energy": "Model minus ASE DFT TOTEN in meV/atom, frames equally weighted. OLS adds elemental "
                  "offsets to model E, minimizing training squared per-atom errors with one row per frame, "
                  "no intercept, and Ti/Al/Zr atomic fractions. Only full-rank complete train is used.",
        "force": "Cartesian component errors in eV/angstrom, pooled over all atoms or only Zr atoms. "
                 "F_parent_balanced_RMSE first averages F squared components within each frame, "
                 "then over frames in each ASE parent_group, then over groups before taking square root.",
        "stress": "Six independent ASE Voigt components xx yy zz yz xz xy, tensile positive, equally weighted. "
                  f"1 eV/A^3 = {1 / units.GPa:.9f} GPa.",
        "paired": "Within-family adapted minus pretrained per parent_group, then equal weight per paired parent; "
                  "negative favors adaptation. Descriptive units, with no assumption of statistical independence.",
        "groups": "parent=extxyz parent_group; source=source_directory (legacy uses original parent_group). "
                  "stage_control_* includes only Zr-free selected host families. legacy_49 is the canonical "
                  "historical test; per-file counts are in scores.csv. Stage and legacy source protocols differ.",
        "prediction_alignment": "Exact ID set and tensor shape for every supplied split. GRACE species and "
                                "embedded DFT labels additionally verified. DPA supplies tensors in ASE atom order "
                                "and has no independent species information in its output.",
        "offsets": offsets,
    }
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "scores.csv", scores, scores[0])
    write_csv(args.out / "frame_errors.csv", frame_rows, frame_rows[0])
    write_csv(args.out / "paired_parents.csv", paired, [
        "family", "model", "split", "cohort", "metric", "n_paired_parents", "n_improved",
        "pre_mean_parent", "ft_mean_parent", "delta_mean_parent", "delta_median_parent"])
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(frame_rows)} model/configuration pairs across {len(errors)} model/splits; {args.out}")


if __name__ == "__main__":
    main()
