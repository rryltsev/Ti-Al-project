"""Compare case-level gamma cells and three-composition trends to quenched measurements."""
import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PROPERTIES = ("a_A", "c_A", "c_over_a")


def slope(x, y):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    return float(x @ y / (x @ x))


def output_for_model(model, records, spec):
    x = []
    y_model = {key: [] for key in PROPERTIES}
    per_seed = {seed: {key: [] for key in PROPERTIES} for seed in spec["seeds"]}
    compositions = []
    for experiment in spec["experiments"]:
        alloy = experiment["alloy"]
        group = [r for r in records.values() if r["alloy"] == alloy]
        good = [r for r in group if r["converged"] and r["gamma_metric_plausible"]]
        valid = {r["seed"] for r in good} == set(spec["seeds"])
        row = dict(alloy=alloy, n_requested=len(spec["seeds"]), n_received=len(group), n_accepted=len(good),
                   all_decorations_accepted=valid, composition_model_at_pct=experiment["composition_model_at_pct"],
                   rejected_ids=[r["id"] for r in group if r not in good], properties={})
        compositions.append(row)
        if not valid:
            continue
        x.append(experiment["composition_model_at_pct"]["Zr"])
        for key in PROPERTIES:
            values = np.array([r[key] for r in good])
            observed = experiment[key] if key != "c_over_a" else experiment["c_A"] / experiment["a_A"]
            mean = float(values.mean())
            row["properties"][key] = dict(experiment=observed, mean=mean, error=mean-observed,
                                          error_pct=100*(mean/observed-1),
                                          decoration_min=float(values.min()), decoration_max=float(values.max()),
                                          decoration_range=float(np.ptp(values)))
            y_model[key].append(mean)
            for r in good:
                per_seed[r["seed"]][key].append(r[key])
    result = dict(model=model, compositions=compositions, trends={})
    if len(x) != len(spec["experiments"]):
        result["trend_status"] = "requires all requested compositions and seeds to pass"
        return result
    result["trend_status"] = "ok"
    x_ref = [r["composition_exp_at_pct"]["Zr"] for r in spec["experiments"]]
    for key in PROPERTIES:
        y_ref = [r[key] if key != "c_over_a" else r["c_A"]/r["a_A"] for r in spec["experiments"]]
        experimental = slope(x_ref, y_ref)
        model_slope = slope(x, y_model[key])
        by_seed = {seed: slope(x, series[key]) for seed, series in per_seed.items()}
        errors = np.array(y_model[key]) - y_ref
        result["trends"][key] = dict(
            measured_slope_per_at_pct_Zr=experimental, model_slope_per_at_pct_Zr=model_slope,
            slope_error_per_at_pct_Zr=model_slope-experimental,
            same_direction=bool(np.sign(experimental) == np.sign(model_slope)),
            slope_by_seed_per_at_pct_Zr=by_seed, decoration_slope_range=float(np.ptp(list(by_seed.values()))),
            three_composition_MAE=float(np.mean(abs(errors))), three_composition_bias=float(errors.mean()))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", default=ROOT / "spec.json", type=Path)
    p.add_argument("--run", action="append", nargs=2, required=True, metavar=("MODEL", "JSON_OR_GLOB"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    spec_hash = hashlib.sha256(args.spec.read_bytes()).hexdigest()
    cases = {c["id"]: c for c in spec["cases"]}
    runs, identities, provenance = {}, {}, {}
    for model, pattern in args.run:
        files = sorted(glob.glob(pattern))
        if not files:
            raise ValueError("No files matching " + pattern)
        records = runs.setdefault(model, {})
        sources = provenance.setdefault(model, [])
        for path in files:
            blob = Path(path).read_bytes()
            data = json.loads(blob)
            signature = data["model_id"], data["driver_sha256"]
            if identities.setdefault(model, signature) != signature or data["spec_sha256"] != spec_hash:
                raise ValueError(f"Incompatible model, driver or spec in {path}")
            source = dict(filename=Path(path).name, sha256=hashlib.sha256(blob).hexdigest(), cases=[])
            if data.get("continuation"):
                source["continuation"] = data["continuation"]
            for row in data["cases"]:
                case = cases[row["id"]]
                if row["id"] in records or any(case[k] != row[k] for k in ("alloy", "seed")):
                    raise ValueError(f"Repeated or inconsistent case {row['id']}")
                stress = float(np.max(np.abs(row["stress_tensile_GPa"])))
                if row["converged"] and (row["max_force_eV_A"] > data["fmax_eV_A"]
                                        or stress > data["stress_limit_GPa"]):
                    raise ValueError(f"Claimed convergence exceeds declared force/stress threshold in {row['id']}")
                audit = dict(id=row["id"], steps=row["steps"], max_force_eV_A=row["max_force_eV_A"],
                             max_abs_stress_GPa=stress, geometry_plausible=row["gamma_metric_plausible"],
                             converged=row["converged"])
                if row.get("continuation"):
                    audit["continuation"] = row["continuation"]
                source["cases"].append(audit)
                records[row["id"]] = row
            sources.append(source)
    models = [dict(model_id=identities[m][0], driver_sha256=identities[m][1],
                   result_files=provenance[m], **output_for_model(m, records, spec))
              for m, records in runs.items()]
    output = dict(source=spec["source"], table=spec["table"], spec_sha256=spec_hash,
                  conditions="0 K stress-free bulk, fixed sublattice occupations versus room-temperature "
                             "diffraction after 1100 C for 200 h and quench.",
                  definition="a=sqrt(basal face area)/4, c=cell volume/basal face area/4. Ordinary least-squares "
                             "slope over the three measured compositions (model uses actual integer composition). "
                             "Each composition has equal weight. The seed range is a decoration sensitivity. "
                             "Al varies slightly and this is a composition-path trend.",
                  neighboring_specimen=spec["adjacent_experiment"], models=models)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
