"""Create common per-phase and paired source-specific results for two property runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def phases(paths):
    rows={}
    for p in paths:
        o=json.loads(p.read_text(encoding="utf-8-sig"))
        for r in o["phases"]:
            if r["id"] in rows:
                raise ValueError("Duplicate phase "+r["id"])
            rows[r["id"]]=r
    return rows


def stable(r):
    return r.get("relax_converged",False) and not r.get("large_structure_change",True)


def collect(spec, records):
    out={}
    for p in spec["phases"]:
        k=p["id"]
        if k not in records:
            continue
        r=records[k]
        row={"id":k,"source":p["source"],"formula":p["formula"],"role":p["role"],
             "relaxed":r.get("relax_converged"),"large_structure_change":r.get("large_structure_change"),
             "residual_stress_GPa":r.get("residual_stress_max_GPa")}
        if stable(r):
            row["V_A3_atom"]=r["relaxed_volume_A3_atom"]
            row["V_error_pct"]=100*(row["V_A3_atom"]/p["volume_A3_atom"]-1)
            refs=p.get("reference_ids",spec["reference_elements"])
            comp=p["composition"]
            if p.get("formation_eV_atom") is not None and all(stable(records.get(refs[s],{})) for s in comp):
                mix=sum(n*records[refs[s]]["relaxed_energy_eV_atom"] for s,n in comp.items())/sum(comp.values())
                row["Hf_eV_atom"]=r["relaxed_energy_eV_atom"]-mix
                row["Hf_error_meV_atom"]=1000*(row["Hf_eV_atom"]-p["formation_eV_atom"])
        e=r.get("elastic",{})
        row["elastic_status"]=e.get("status","")
        row["min_eigen_GPa"]=e.get("minimum_stiffness_eigenvalue_GPa")
        row["elastic_step_difference_max_GPa"]=e.get("max_minor_amplitude_difference_GPa")
        if e.get("status")=="ok" and stable(r):
            c=np.array(e["Cij_GPa"]); ref=np.array(p["Cij_GPa"])
            row["C_RMSE_GPa"]=float(np.sqrt(np.mean(((c-ref)[np.triu_indices(6)])**2)))
            for i,j in [(0,0),(0,1),(0,2),(2,2),(3,3),(5,5)]:
                row[f"C{i+1}{j+1}_GPa"]=float(c[i,j])
            for key in ("K_VRH_GPa","G_VRH_GPa"):
                if e["minimum_stiffness_eigenvalue_GPa"]>0 and key in e and key in p:
                    row[key]=e[key]
                    row[key+"_error"]=e[key]-p[key]
        out[k]=row
    return out


def compare(spec, pre, ft):
    out=[]
    for source in sorted({p["source"] for p in spec["phases"]}):
        for tier in ("ternary","control"):
            refs=[p for p in spec["phases"] if p["source"]==source and (p["role"]=="ternary")== (tier=="ternary")]
            for metric in ["Hf_error_meV_atom","V_error_pct","C_RMSE_GPa","K_VRH_GPa_error","G_VRH_GPa_error"]:
                ids=[p["id"] for p in refs if metric in pre.get(p["id"],{}) and metric in ft.get(p["id"],{})]
                if metric.startswith("Hf"):
                    ids=[k for k in ids if next(p for p in refs if p["id"]==k)["role"]!="element_reference"]
                if not ids:
                    continue
                err=np.abs([[model[k][metric] for k in ids] for model in (pre,ft)])
                out.append(dict(source=source,cohort=tier,metric=metric,paired_n=len(ids),
                                pre_mean_abs=float(err[0].mean()),ft_mean_abs=float(err[1].mean()),
                                improved=int((err[1]<err[0]).sum()),comparable_ids=" ".join(ids)))
    return out


def write(path, rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8-sig") as fp:
        w=csv.DictWriter(fp,fieldnames=keys);w.writeheader();w.writerows(rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--pre",type=Path,nargs="+",required=True)
    ap.add_argument("--ft",type=Path,nargs="+",required=True)
    ap.add_argument("--spec",type=Path,default=Path(__file__).resolve().parents[1]/"references/benchmark.json")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    spec=json.loads(args.spec.read_text(encoding="utf-8-sig"))
    pre,ft=[collect(spec,phases(paths)) for paths in (args.pre,args.ft)]
    args.out.mkdir(parents=True,exist_ok=True)
    write(args.out/"properties_by_phase.csv",[dict(model=m,**r) for m,rs in (("pretrained",pre),("finetuned",ft)) for r in rs.values()])
    write(args.out/"property_comparison.csv",compare(spec,pre,ft))
