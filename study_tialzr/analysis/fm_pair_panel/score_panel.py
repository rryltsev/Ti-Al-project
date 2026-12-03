"""Compare the three FM pairs using preregistration.md; all force metrics in eV/Å."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1] / "scripts"))
from verify_handoff import reference_frames

GPA = 160.21766208
ELEMENTS = ("Ti", "Al", "Zr", "Si")
TARGET = "DPA4C-Air"
HIGH_ERROR = 0.15
MODELS = ("DPA4-Air", TARGET, "GRACE")


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def catalog():
    full = {r["config_id"]: r for r in csv_rows(BASE / "evaluation_manifest.csv")}
    mapping = {r["si_panel_id"]: r["evaluation_id"] for r in csv_rows(BASE / "si/evaluation_mapping24.csv")}
    meta = full.copy()
    si = []
    for r in csv_rows(BASE / "si/panel.csv"):
        key = r["config_id"]
        if r["status"] == "DFT_existing":
            eval_id = mapping[key]
            assert full[eval_id]["geometry_sha256"] == r["geometry_sha256_1e7"]
            si.append(eval_id)
        elif r["status"] == "needs_DFT":
            assert key not in meta
            symbols = [s for s in ELEMENTS if int(r[s])]
            # Existing pools have known topology (equiatomic liquid or silicide);
            # designed alloy hosts are embedded explicitly in their parent group.
            if key.startswith("liquid/"):
                topology = "TiAlZrSi"
            elif key.startswith("strain/"):
                topology = key.split("/")[1].split("_")[0]
            else:
                topology = r["parent_group"].split("_")[-1]
            meta[key] = dict(config_id=key, domain=r["domain"], source_directory=key,
                             parent_group=r["parent_group"], topology=topology,
                             composition="-".join(symbols), geometry_sha256=r["geometry_sha256_1e7"],
                             **{"n" + s: r[s] for s in ELEMENTS})
            si.append(key)
    cohorts = {"all_DFT": (list(full), 62),
               "Ti-Al-Zr": ([k for k, r in full.items() if r["composition"] == "Ti-Al-Zr"], 5),
               "Ti-Al-Zr-Si": ([k for k, r in full.items() if r["composition"] == "Ti-Al-Zr-Si"], 3),
               "Si24_DFT": ([k for k in si if k in full], 6), "Si34": (si, 8)}
    assert [len(v[0]) for v in cohorts.values()] == [310, 21, 12, 24, 34]
    return meta, cohorts


def read_predictions(paths, meta):
    values = {}
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                k = row["config_id"]
                if k not in meta or k in values:
                    raise ValueError(f"Unexpected or repeated prediction {k} in {path}")
                n = sum(int(meta[k]["n" + s]) for s in ELEMENTS)
                vals = (float(row["energy_eV"]), np.asarray(row["forces_eV_A"]),
                        np.asarray(row["stress_eV_A3"]))
                if vals[1].shape != (n, 3) or vals[2].shape != (6,) or not all(np.all(np.isfinite(a)) for a in vals):
                    raise ValueError(f"Invalid E/F/stress at {k} in {path}")
                values[k] = vals
    return values


def differences(first, second):
    e, forces, stress = [a - b for a, b in zip(first, second)]
    square = np.square(forces)
    sites = np.sqrt(square.mean(axis=1))
    worst = int(np.argmax(sites))
    return dict(E_abs_meV_atom=1000 * abs(e) / len(sites), F_component_sse=float(square.sum()),
                F_cell_rms=float(np.sqrt(square.mean())), F_max_site=float(sites[worst]), F_max_atom0=worst,
                stress6_sse_GPa2=float(np.square(stress * GPA).sum()),
                stress6_RMS_GPa=float(np.sqrt(np.square(stress * GPA).mean())), n_atoms=len(sites))


def rank(descending_values):
    order = sorted(descending_values, key=lambda k: (-descending_values[k], k))
    ranks = {}
    last = None
    for i, k in enumerate(order, 1):
        if descending_values[k] != last:
            current = i
        ranks[k] = current
        last = descending_values[k]
    return ranks, order


def tie_key(label, key):
    return hashlib.sha256(f"20261203|{label}|{key}".encode()).digest(), key


def quotas(k):
    fractions = (2 * k, k, k)
    out = [n // 4 for n in fractions]
    for i in sorted(range(3), key=lambda j: (-(fractions[j] % 4), j))[:k - sum(out)]:
        out[i] += 1
    return out


def selections(keys, k, comparison, meta):
    max_rank, max_order = rank({key: comparison[key]["F_max_site"] for key in keys})
    rms_rank, _ = rank({key: comparison[key]["F_cell_rms"] for key in keys})
    combined = {key: (max_rank[key] + rms_rank[key]) / 2 for key in keys}
    ordering = sorted(keys, key=lambda key: (combined[key], key))
    n_high, n_diverse, n_audit = quotas(k)
    selected = {key: "high_disagreement" for key in ordering[:n_high]}
    strata = {key: (meta[key]["domain"],meta[key]["composition"],meta[key]["topology"]) for key in keys}
    for _ in range(n_diverse):
        groups = Counter(meta[key]["parent_group"] for key in selected)
        strata_count = Counter(strata[key] for key in selected)
        key = min((key for key in keys if key not in selected),
                  key=lambda key:(strata_count[strata[key]], groups[meta[key]["parent_group"]], tie_key("diversity", key)))
        selected[key] = "diversity"
    low = [key for key in ordering[len(keys) // 2:] if key not in selected]
    for key in sorted(low, key=lambda key: tie_key("audit", key))[:n_audit]:
        selected[key] = "agreement_audit"
    assert len(selected) == k
    rule = {"top_max":{key:"max_site" for key in max_order[:k]}, "mixed":selected}
    return rule, max_rank, rms_rank, combined


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def si_bounds(out, keys, k, target, external, selection):
    """Combine force-error ordering only, after the separate source-level reports."""
    primary = reference_frames(BASE/"refs/evaluation_dft.extxyz",310)
    refs = {key:(e,np.asarray(f),np.asarray(s)) for key,(e,f,s) in primary.items() if key in keys}
    refs.update(external)
    assert len(refs)==30 and k==8 and len(keys)==34
    if not set(refs) <= target.keys():
        return
    errors = {key:differences(target[key],ref)["F_max_site"] for key,ref in refs.items()}
    _, worst = rank(errors)
    output, known_rows = [], []
    for pair,method in sorted({(r["pair"],r["method"]) for r in selection}):
        selected = {r["config_id"] for r in selection if r["pair"]==pair and r["method"]==method and r["selected"]}
        unlabelled = set(keys)-refs.keys()
        selected_unknown = len(selected & unlabelled)
        lower, upper = [],[]
        # If j missing labels belong to the true top k, the remaining k-j
        # worst must be the first k-j in the observed ranking.
        for j in range(min(k,len(unlabelled))+1):
            fixed_hits = len(selected.intersection(worst[:k-j]))
            lower.append(fixed_hits + max(0,j-(len(unlabelled)-selected_unknown)))
            upper.append(fixed_hits + min(j,selected_unknown))
        above = {key for key,v in errors.items() if v>HIGH_ERROR}
        output.append(dict(pair=pair,method=method,N=34,k=k,DFT_primary=24,VASP_archive=6,unknown=4,
                           chosen_known=k-selected_unknown,chosen_unknown=selected_unknown,
                           lower_hits_top8=min(lower),upper_hits_top8=max(upper),
                           lower_recall_top8=min(lower)/k,upper_recall_top8=max(upper)/k,
                           n_known_above_015=len(above),missed_known_above_015=len(above-selected)))
        for i,key in enumerate(worst,1):
            known_rows.append(dict(pair=pair,method=method,rank_among_30=i,config_id=key,
                                   source="archived_VASP" if key in external else "primary_DFT",
                                   target_site_max_eV_A=errors[key],selected=int(key in selected),
                                   missed_above_015=int(key in above and key not in selected)))
    write_csv(out/"si34_force_bounds.csv",output)
    write_csv(out/"si34_known30.csv",known_rows)


def main(args):
    scope = getattr(args, "scope", "primary")
    if scope == "secondary":
        source = BASE / "secondary/secondary_manifest.csv"
        meta = {r["config_id"]:r for r in csv_rows(source)}
        cohorts = {group:([k for k,r in meta.items() if r["cohort"] == group],budget)
                   for group,budget in (("TiAlZr_legacy36",8),("TiAlSi_new4",2))}
        done = [k for k,r in meta.items() if r["cohort"]=="TiAlZr_legacy36" and r["source_state"]=="DONE"]
        cohorts["TiAlZr_legacy_DONE21"] = done,4
        assert [len(v[0]) for v in cohorts.values()] == [36,4,21]
        dft_path = BASE / "secondary/secondary_refs.extxyz"
        nrefs = 40
        paths = [source, BASE / "secondary/preregistration.md"]
    else:
        meta, cohorts = catalog()
        paths = [BASE/"evaluation_manifest.csv",BASE/"si/panel.csv",BASE/"si/evaluation_mapping24.csv"]
        if scope == "si6":
            # Preserve the original ranking of all 34. Assess only the six
            # matched external VASP entries to keep energy and stress consistent.
            cohorts = {"Si34_external6":cohorts["Si34"]}
            dft_path = BASE / "refs/legacy_fast_202610/six_geometry_matched.extxyz"
            nrefs = 6
        else:
            dft_path = BASE / "refs/evaluation_dft.extxyz"
            nrefs = 310
    refs = {k: (e,np.asarray(f),np.asarray(s)) for k,(e,f,s) in reference_frames(dft_path,nrefs).items()}
    assert set(refs) <= set(meta)
    inputs = dict(zip(MODELS, (args.air, args.compact, args.grace)))
    pred = {label: read_predictions(paths,meta) for label,paths in inputs.items() if paths}
    errs = {name:{k:differences(v,refs[k]) for k,v in vals.items() if k in refs} for name,vals in pred.items()}
    comparisons = {}
    for a, b in combinations(pred, 2):
        common = pred[a].keys() & pred[b].keys()
        comparisons[a,b] = {k:differences(pred[a][k],pred[b][k]) for k in common}
        errs[f"mean({a},{b})"] = {k:differences(tuple((x+y)/2 for x,y in zip(pred[a][k],pred[b][k])),refs[k])
                                   for k in common if k in refs}

    metrics, selection_rows, summary, missed, coverage = [], [], [], [], []
    for cohort,(keys,k) in cohorts.items():
        labelled = [key for key in keys if key in refs]
        for name, per in errs.items():
            if not set(labelled) <= per.keys():
                continue
            largest = [per[key] for key in labelled]
            atoms = sum(r["n_atoms"] for r in largest)
            metrics.append(dict(cohort=cohort, model=name, labelled_frames=len(largest), atoms=atoms,
                                raw_E_MAE_meV_atom=float(np.mean([r["E_abs_meV_atom"] for r in largest])),
                                F_component_RMSE_eV_A=np.sqrt(sum(r["F_component_sse"] for r in largest)/(3*atoms)),
                                stress_RMSE_GPa=np.sqrt(sum(r["stress6_sse_GPa2"] for r in largest)/(6*len(largest)))))
        for (a,b), cmp in comparisons.items():
            pair = f"{a}+{b}"
            complete = set(keys) <= cmp.keys()
            coverage.append(dict(cohort=cohort,pair=pair,expected=len(keys),available=len(set(keys)&cmp.keys()),
                                 produced=complete))
            if not complete:
                continue
            methods,mrank,rrank,avg_rank = selections(keys,k,cmp,meta)
            common_errors = errs.get(TARGET,{})
            has_truth = set(keys) <= common_errors.keys()
            dft_ranks, worst = rank({key:common_errors[key]["F_max_site"] for key in labelled if key in common_errors}) if has_truth else ({},[])
            positives = {key for key in keys if key in common_errors and common_errors[key]["F_max_site"] > HIGH_ERROR}
            for method,taken in methods.items():
                found = len(set(worst[:k]) & taken.keys())
                shared = dict(cohort=cohort,pair=pair,method=method)
                chosen_labelled = set(labelled)&taken.keys()
                selected_sizes = [cmp[key]["n_atoms"] for key in taken]
                summary.append(dict(**shared,N=len(keys),budget=k,selected_with_DFT=len(chosen_labelled),
                                    selected_without_DFT=k-len(chosen_labelled),DFT_target_complete=has_truth,
                                    hits_top_B=found if has_truth else "",recall_top_B=found/k if has_truth else "",
                                    random_expected_hits_B=k*k/len(keys) if has_truth else "",
                                    n_above_015=len(positives) if has_truth else "",
                                    found_above_015=len(positives & taken.keys()) if has_truth else "",
                                    n_selected_parent_groups=len({meta[key]["parent_group"] for key in taken}),
                                    selected_atoms_sum=sum(selected_sizes),selected_atoms_min=min(selected_sizes),
                                    selected_atoms_max=max(selected_sizes)))
                if has_truth:
                    for key in (key for key in worst[:k] if key not in taken):
                        missed.append(dict(**shared,config_id=key,DFT_target_rank=dft_ranks[key],
                                           F_target_max_site=common_errors[key]["F_max_site"],site_disagreement_rank=mrank[key],
                                           domain=meta[key]["domain"],composition=meta[key]["composition"]))
                for key in keys:
                    info = meta[key]
                    row = dict(**shared,config_id=key,domain=info["domain"],composition=info["composition"],
                               parent_group=info["parent_group"],has_DFT=key in refs,
                               selected=int(key in taken),reason=taken.get(key,""),rank_max=mrank[key],rank_rms=rrank[key],
                               rank_average=avg_rank[key],DFT_target_rank=dft_ranks.get(key,""))
                    for field in ("F_max_site","F_cell_rms","F_max_atom0","E_abs_meV_atom","stress6_RMS_GPa"):
                        row["pair_delta_"+field] = cmp[key][field]
                    for name, prefix in ((a,"member_A"),(b,"member_B"),(f"mean({a},{b})","mean"),(TARGET,"target")):
                        err = errs.get(name,{}).get(key,{})
                        for field in ("F_max_site","F_cell_rms","E_abs_meV_atom","stress6_RMS_GPa"):
                            row[prefix+"_"+field] = err.get(field,"")
                    selection_rows.append(row)
    out = args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    for name, rows in (("metrics",metrics),("selection",selection_rows),("selection_summary",summary),("missed",missed),("coverage",coverage)):
        write_csv(out / f"{name}.csv",rows)
    if scope == "si6":
        keys,k = cohorts["Si34_external6"]
        si_bounds(out,keys,k,pred.get(TARGET,{}),refs,selection_rows)
        paths.append(BASE/"refs/evaluation_dft.extxyz")
    paths.extend([dft_path,BASE/"preregistration.md",Path(__file__)])
    report = {"inputs":{name:{str(p):digest(p) for p in paths} for name,paths in inputs.items() if paths},
              "scope":scope,"supporting_inputs":{str(p):digest(p) for p in paths},"n_predictions":{n:len(p) for n,p in pred.items()}}
    (out/"provenance.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(f"Scored {len(summary)} comparisons. See {out / 'selection_summary.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("air","compact","grace"):
        parser.add_argument("--"+opt,type=Path,nargs="+")
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--scope",choices=("primary","secondary","si6"),default="primary")
    options = parser.parse_args()
    if not any([options.air,options.compact,options.grace]):
        parser.error("Provide at least one model prediction file")
    main(options)
