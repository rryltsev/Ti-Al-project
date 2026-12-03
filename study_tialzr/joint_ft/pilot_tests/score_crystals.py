"""Apply the pilot's original property and gamma scorers to the four frozen exports."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[1]
sys.path.insert(0, str(STUDY / "analysis"))
import score_properties


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        columns = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def common_properties(spec, records):
    rows = []
    for source in sorted({p["source"] for p in spec["phases"]}):
        for cohort in ("ternary", "control"):
            group = [p for p in spec["phases"] if p["source"] == source and
                     (p["role"] == "ternary") == (cohort == "ternary")]
            for metric in ("Hf_error_meV_atom", "V_error_pct", "C_RMSE_GPa",
                           "K_VRH_GPa_error", "G_VRH_GPa_error"):
                ids = [p["id"] for p in group if (not metric.startswith("Hf") or p["role"] != "element_reference")
                       and all(metric in run.get(p["id"], {}) for run in records.values())]
                if ids:
                    row = dict(source=source, cohort=cohort, metric=metric, n=len(ids), ids=" ".join(ids))
                    row.update({name: sum(abs(run[cid][metric]) for cid in ids)/len(ids) for name, run in records.items()})
                    rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Score completed physics panels during a run")
    parser.add_argument("--lora16", action="store_true", help="Also include the DPA4-Air rank-16 variant")
    args = parser.parse_args()
    target = ROOT / "crystals"
    target.mkdir(exist_ok=True)
    ref_path = STUDY / "references/benchmark.json"
    gamma_dir = STUDY / "gamma_lattice"
    spec = read(ref_path)
    gamma_spec = read(gamma_dir / "spec.json")
    expected_phases = {p["id"] for p in spec["phases"]}
    expected_cases = {r["id"] for r in gamma_spec["cases"]}
    phases, comparisons, offsets = [], [], []
    gamma_args = []
    checked = {}
    pending = []
    all_runs = {}
    for state in ("pretrained", "finetuned"):
        archived = {"DPA4-Neo": [STUDY / "dpa4/collected/21035472" / (state+"-properties.json")],
                    "GRACE": sorted((STUDY / "grace/results/properties").glob(state+"-*.json"))}
        for family, paths in archived.items():
            all_runs[family+"_"+state] = score_properties.collect(spec, score_properties.phases(paths))
            for path in paths:
                checked[str(path.relative_to(STUDY))] = digest(path)
    for branch, family in (("air", "DPA4-Air"), ("cair", "DPA4C-Air")):
        pair = {}
        states = ["pretrained", "finetuned"]
        if args.lora16 and branch == "air":
            states.append("lora16")
        for state in states:
            results = ROOT / ("air_lora16" if state == "lora16" else branch) / "collected"
            label = family + "_" + state
            f = results / (state + "-properties.json")
            gamma = results / (state + "-gamma.json")
            if args.partial and not gamma.is_file():
                pending.append(label + "/gamma")
            else:
                gamma_data = read(gamma)
                if ({r["id"] for r in gamma_data["cases"]} != expected_cases or
                    gamma_data["driver_sha256"] != digest(gamma_dir / "run_gamma.py")):
                    raise ValueError(f"Gamma coverage or driver differs in {gamma}")
                gamma_args.extend(["--run", label, str(gamma)])
                checked[str(gamma.relative_to(ROOT))] = digest(gamma)
            if args.partial and not f.is_file():
                pending.append(label + "/phases")
                continue
            data = read(f)
            if (data["reference_sha256"] != digest(ref_path) or
                data["driver_sha256"] != digest(STUDY / "properties/run_properties.py") or
                data["amplitudes"] != [0.005, 0.01]):
                raise ValueError(f"Different phase benchmark in {f}")
            rows = score_properties.phases([f])
            if rows.keys() != expected_phases:
                raise ValueError(f"Phase coverage differs in {f}")
            for row in rows.values():
                if "elastic" in row and row["elastic"]["status"] == "ok":
                    if len(row["elastic"]["Cij_GPa"]) != 6 or row["elastic"]["strain_failure"]:
                        raise ValueError(row["id"])
            pair[state] = score_properties.collect(spec, rows)
            all_runs[label] = pair[state]
            phases.extend(dict(family=family, model=state, **r) for r in pair[state].values())
            if all(score_properties.stable(rows[k]) for k in ("mp-46", "mp-72")):
                offsets.append(dict(family=family, model=state,
                                    hcp_minus_omega_meV_atom=1000*(rows["mp-46"]["relaxed_energy_eV_atom"] -
                                                                   rows["mp-72"]["relaxed_energy_eV_atom"])))
            checked[str(f.relative_to(ROOT))] = digest(f)
        for state in states[1:]:
            if "pretrained" in pair and state in pair:
                comparisons.extend(dict(family=family, variant=state, **r) for r in
                                   score_properties.compare(spec, pair["pretrained"], pair[state]))
    subprocess.run([sys.executable, "-B", str(gamma_dir / "score_gamma.py"), "--spec", str(gamma_dir / "spec.json"),
                    *gamma_args, "--out", str(target / "gamma.json")], check=True)
    write_table(target / "properties_by_phase.csv", phases)
    write_table(target / "paired_properties.csv", comparisons)
    write_table(target / "common_phases.csv", common_properties(spec, all_runs))
    write_table(target / "Ti_reference.csv", offsets)
    (target / "input_sha256.json").write_text(json.dumps(checked, indent=2) + "\n", encoding="utf-8")
    (target / "status.json").write_text(json.dumps({"complete": not pending, "pending": pending}, indent=2) + "\n")


if __name__ == "__main__":
    main()
