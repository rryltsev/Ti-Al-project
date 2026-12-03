"""0 K bulk-property comparison on archived reference structures using an ASE calculator."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from ase import units
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.optimize import BFGS

ORDER = [(0,0),(1,1),(2,2),(1,2),(0,2),(0,1)]
AMPLITUDES = (0.005,0.01)
ELEMENTS = {"Al","Ti","Zr"}


def dump(path, output):
    tmp = path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def max_force(atoms):
    return float(np.linalg.norm(atoms.get_forces(), axis=1).max())


def moduli(stiffness):
    a=stiffness
    n=float(np.trace(a[:3,:3]))
    o=float(a[0,1]+a[0,2]+a[1,2])
    t=float(np.trace(a[3:,3:]))
    k_v=(n+2*o)/9
    g_v=(n-o+3*t)/15
    result={"K_V_GPa":k_v,"G_V_GPa":g_v}
    if np.linalg.eigvalsh(a).min()<=0:
        return result
    s=np.linalg.inv(a)
    n=float(np.trace(s[:3,:3]))
    o=float(s[0,1]+s[0,2]+s[1,2])
    t=float(np.trace(s[3:,3:]))
    k_r=1/(n+2*o)
    g_r=15/(4*(n-o)+3*t)
    result.update(K_R_GPa=k_r,G_R_GPa=g_r,K_VRH_GPa=(k_r+k_v)/2,G_VRH_GPa=(g_v+g_r)/2)
    return result


def response(atoms, calculator, mode, amplitude):
    d=np.eye(3)
    i,j=ORDER[mode]
    if i==j:
        d[i,i]+=amplitude
    else:
        d[i,j]=d[j,i]=amplitude/2
    a=atoms.copy()
    a.set_cell(atoms.cell.array @ d.T, scale_atoms=True)
    a.calc=calculator
    opt=BFGS(a,logfile=None,maxstep=0.055)
    ok=bool(opt.run(fmax=0.001,steps=65))
    stress=np.asarray(a.get_stress(),float)/units.GPa
    if not np.isfinite(stress).all():
        raise FloatingPointError("nonfinite model stress")
    return stress,ok,int(opt.nsteps)


def elasticity(atoms, calculator):
    cvs=[]
    failed=[]
    for amplitude in AMPLITUDES:
        tensor=np.zeros((6,6))
        for mode in range(6):
            plus,ok_plus,np_=response(atoms,calculator,mode,amplitude)
            minus,ok_minus,nm=response(atoms,calculator,mode,-amplitude)
            tensor[:,mode]=(plus-minus)/(2*amplitude)
            if not (ok_plus and ok_minus):
                failed.append(dict(mode=mode,amplitude=amplitude,plus_steps=np_,minus_steps=nm))
        cvs.append(tensor)
    # Fit sigma = sigma0 + C*eps across both symmetric amplitudes.
    stiffness=np.average(cvs,axis=0,weights=np.square(AMPLITUDES))
    symmetric=(stiffness+stiffness.T)/2
    ans={"status":"ok" if not failed else "ionic_unconverged","strain_failure":failed,
         "Cij_GPa":symmetric.tolist(),"raw_Cij_GPa":stiffness.tolist(),
         "max_minor_amplitude_difference_GPa":float(np.abs(cvs[1]-cvs[0]).max()),
         "max_asymmetry_GPa":float(np.abs(stiffness-stiffness.T).max()),
         "minimum_stiffness_eigenvalue_GPa":float(np.linalg.eigvalsh(symmetric).min())}
    ans.update(moduli(symmetric))
    return ans


def run_phase(phase, root, calculator):
    path=root/phase["structure_file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==phase["structure_sha256"],path
    a=read(path,format="vasp")
    assert a.pbc.all() and set(a.get_chemical_symbols())<=ELEMENTS
    original_cell=a.cell.array.copy()
    original_s=a.get_scaled_positions(wrap=False)
    a.calc=calculator
    result={"id":phase["id"], "reference_source":phase["source"],
            "n_atoms":len(a),"fixed_energy_eV_atom":float(a.get_potential_energy()/len(a)),
            "fixed_Fmax_eV_A":max_force(a),"fixed_stress_GPa":(a.get_stress()/units.GPa).tolist()}
    # Stress-free cell, all ionic degrees of freedom, same Cartesian frame for both models.
    opt=BFGS(FrechetCellFilter(a),logfile=None,maxstep=0.06)
    ok=bool(opt.run(fmax=0.0015,steps=120))
    result["relax_steps"]=int(opt.nsteps)
    fmax=max_force(a)
    stress=float(np.max(np.abs(a.get_stress()/units.GPa)))
    change=np.linalg.solve(original_cell,a.cell.array)
    principal_stretches=np.linalg.svd(change,compute_uv=False)
    sd=a.get_scaled_positions(wrap=False)-original_s
    max_move=float(np.max(np.linalg.norm((sd-np.rint(sd))@a.cell.array,axis=1)))
    good=bool(ok and stress<0.15 and fmax<0.003)
    result.update(relaxed_energy_eV_atom=float(a.get_potential_energy()/len(a)),
                  relaxed_volume_A3_atom=float(a.get_volume()/len(a)),relaxed_cell_A=a.cell.array.tolist(),
                  relaxed_fractional=a.get_scaled_positions().tolist(),relaxed_Fmax_eV_A=fmax,
                  residual_stress_max_GPa=stress,relax_converged=good,
                  principal_stretches=principal_stretches.tolist(),max_internal_shift_A=max_move,
                  large_structure_change=bool(max_move>0.65 or max(abs(principal_stretches-1))>0.12))
    result["volume_error_pct"]=100*(result["relaxed_volume_A3_atom"]/phase["volume_A3_atom"]-1)
    if "Cij_GPa" in phase:
        if good and not result["large_structure_change"]:
            e=elasticity(a,calculator)
            diff=np.array(e["Cij_GPa"])-np.array(phase["Cij_GPa"])
            e["Cij_upper_RMSE_GPa"]=float(np.sqrt(np.mean(diff[np.triu_indices(6)]**2)))
            for prop in ("K_VRH_GPa","G_VRH_GPa"):
                if prop in e and prop in phase:
                    e[prop+"_error"]=e[prop]-phase[prop]
            result["elastic"]=e
        else:
            result["elastic"]={"status":"unstable_or_unconverged_reference_structure"}
    return result


def add_formation(spec, rows):
    byid={r["id"]:r for r in rows}
    for p in spec["phases"]:
        if p["id"] not in byid or p.get("formation_eV_atom") is None:
            continue
        r=byid[p["id"]]
        refs=p.get("reference_ids",spec["reference_elements"])
        comp=p["composition"]
        refrows=[byid.get(refs[s],{}) for s in comp]
        if not all(x.get("relax_converged") and not x["large_structure_change"] for x in [r]+refrows):
            continue
        mixed=sum(n*byid[refs[s]]["relaxed_energy_eV_atom"] for s,n in comp.items())/sum(comp.values())
        r["formation_eV_atom"]=r["relaxed_energy_eV_atom"]-mixed
        r["formation_error_meV_atom"]=1000*(r["formation_eV_atom"]-p["formation_eV_atom"])


def benchmark(calculator, ref_spec_path, output_json_path):
    spec_path=Path(ref_spec_path)
    target=Path(output_json_path)
    target.parent.mkdir(parents=True,exist_ok=True)
    spec=json.loads(spec_path.read_text(encoding="utf-8-sig"))
    subset=set(filter(None,os.environ.get("TIALZR_PHASE_IDS","").split(",")))
    if subset-set(p["id"] for p in spec["phases"]):
        raise ValueError("Unknown phase ID in TIALZR_PHASE_IDS")
    out={"reference_sha256":hashlib.sha256(spec_path.read_bytes()).hexdigest(),
         "driver_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "amplitudes":AMPLITUDES,"phases":[]}
    for p in spec["phases"]:
        if subset and p["id"] not in subset:
            continue
        start=time.monotonic()
        row=run_phase(p,spec_path.parent,calculator)
        row["elapsed_s"]=time.monotonic()-start
        out["phases"].append(row)
        add_formation(spec,out["phases"])
        dump(target,out)
        print("properties",p["id"],row["relax_converged"],round(row["elapsed_s"],2),flush=True)
    return out
