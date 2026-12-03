"""Summarize unchanged validation or test references and FM predictions by source and domain."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shlex

import numpy as np


def references(path):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for size in stream:
            n = int(size)
            info = dict(item.split("=", 1) for item in shlex.split(next(stream)) if "=" in item)
            fields = info["Properties"].split(":")
            offset = 0
            columns = {}
            for name, kind, width in zip(fields[::3], fields[1::3], fields[2::3]):
                columns[name] = slice(offset, offset + int(width))
                offset += int(width)
            cid = info["config_id"]
            if cid in result:
                raise ValueError(f"Repeated reference ID {cid}")
            atoms = [next(stream).split() for _ in range(n)]
            forces = np.array([row[columns["forces"]] for row in atoms], dtype=float)
            symbols = np.array([row[columns["species"]][0] for row in atoms])
            stress = np.fromstring(info["stress"], sep=" ")
            if stress.size == 9:
                stress = stress[[0, 4, 8, 5, 2, 1]]
            assert forces.shape == (n, 3) and stress.shape == (6,)
            result[cid] = (info, float(info["energy"]), forces, stress, symbols)
    return result


def measure(reference, prediction):
    info, energy, force, stress, symbols = reference
    predicted_f = np.asarray(prediction["forces_eV_A"], dtype=float)
    predicted_s = np.asarray(prediction["stress_eV_A3"], dtype=float)
    if predicted_f.shape != force.shape or predicted_s.shape != stress.shape:
        raise ValueError(f"Incompatible dimensions at {info['config_id']}")
    df = predicted_f - force
    ds = (predicted_s - stress) * 160.21766208
    de = (float(prediction["energy_eV"]) - energy) * 1000 / len(force)
    if not np.isfinite(de) or not np.all(np.isfinite(df)) or not np.all(np.isfinite(ds)):
        raise ValueError(f"Nonfinite values at {info['config_id']}")
    return dict(config_id=info["config_id"], source=info["source_protocol"], domain=info["domain"],
                group=info.get("split_group") or info["parent_group"], n=len(force), n_zr=int(sum(symbols == "Zr")),
                energy_diff_meV_atom=de, force_component_mse=float(np.mean(df**2)),
                zr_component_mse=float(np.mean(df[symbols == "Zr"]**2)),
                max_site_error_eV_A=float(np.max(np.linalg.norm(df, axis=1))),
                stress_component_mse_GPa2=float(np.mean(ds**2)), pressure_diff_GPa=-float(np.mean(ds[:3])))


def summarize(rows):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row["force_component_mse"])
    return dict(frames=len(rows), groups=len(by_group), atoms=sum(r["n"] for r in rows),
                F_RMSE_eV_A=float(np.sqrt(np.average([r["force_component_mse"] for r in rows],
                                                      weights=[r["n"] for r in rows]))),
                F_group_RMSE_eV_A=float(np.sqrt(np.mean([np.mean(v) for v in by_group.values()]))),
                F_Zr_RMSE_eV_A=float(np.sqrt(np.average([r["zr_component_mse"] for r in rows],
                                                         weights=[r["n_zr"] for r in rows]))),
                max_site_error_eV_A=max(r["max_site_error_eV_A"] for r in rows))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prediction", nargs=2, action="append", required=True, metavar=("NAME", "JSONL"))
    args = parser.parse_args()
    refs = references(args.reference)
    all_rows, summary = [], []
    hashes = {args.reference.name: hashlib.sha256(args.reference.read_bytes()).hexdigest()}
    for name, filename in args.prediction:
        path = Path(filename)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        lines = [json.loads(line) for line in path.read_text().splitlines()]
        if {r["config_id"] for r in lines} != set(refs) or len(lines) != len(refs):
            raise ValueError(f"Incomplete or repeated IDs in {path}")
        groups = defaultdict(list)
        for r in lines:
            row = dict(model=name, **measure(refs[r["config_id"]], r))
            all_rows.append(row)
            for key in (("all", "all"), ("domain", row["domain"]), ("source", row["source"]),
                        ("source_domain", row["source"] + "/" + row["domain"])):
                groups[key].append(row)
        for (kind, value), rows in groups.items():
            # Cross-source energy and stress are meaningful only as separate diagnostics.
            same_protocol = len({r["source"] for r in rows}) == 1
            summary.append(dict(model=name, dimension=kind, subset=value, **summarize(rows),
                                E_MAE_meV_atom=float(np.mean([abs(r["energy_diff_meV_atom"]) for r in rows])) if same_protocol else "",
                                S_RMSE_GPa=float(np.sqrt(np.mean([r["stress_component_mse_GPa2"] for r in rows]))) if same_protocol else "",
                                P_RMSE_GPa=float(np.sqrt(np.mean([r["pressure_diff_GPa"]**2 for r in rows]))) if same_protocol else ""))
    args.output.mkdir(exist_ok=True, parents=True)
    write_csv(args.output/"metrics.csv", summary)
    write_csv(args.output/"frames.csv", all_rows)
    (args.output/"input_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    main()
