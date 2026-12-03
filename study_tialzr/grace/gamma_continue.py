"""Continue one Frechet-filter stop until the original physical tolerance passes."""
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from ase import units
from ase.filters import FrechetCellFilter
from ase.io import iread
from ase.optimize import LBFGS
from backend import calculator,native,save,sha
sys.path.insert(0,str(Path("gamma_lattice").resolve()))
from run_gamma import FMAX, STRESS_LIMIT_GPA, projected

def main():
    start=time.monotonic()
    cid="Z6-s9173"
    target=Path("gamma_results")/f"finetuned-{cid}.json"
    old=target.parent/"original"/target.name
    old.parent.mkdir(exist_ok=True)
    if not old.exists():
        shutil.copyfile(target,old)
    data=json.loads(old.read_text())
    row=data["cases"][0]
    assert row["id"]==cid and not row["converged"] and row["steps"]<data["max_steps"]
    lock=json.loads(Path("selection.json").read_text())
    prefix=Path("models")/lock["best_finetuned"]
    assert all(sha(prefix/n)==v for n,v in lock["best_finetuned_hashes"].items())
    specp=Path("gamma_lattice/spec.json")
    spec=json.loads(specp.read_text())
    assert sha(specp)==data["spec_sha256"]
    coords=specp.parent/spec["input_file"]
    assert sha(coords)==spec["input_sha256"]
    a=next(a for a in iread(coords,index=":",format="extxyz") if a.info["config_id"]==cid)
    original=a.get_scaled_positions(wrap=False)
    a.set_cell(row["relaxed_cell_A"],scale_atoms=False)
    a.set_scaled_positions(row["relaxed_fractional"])
    a.calc=calculator(native(prefix/"checkpoint"))
    actual_before=float(np.linalg.norm(a.get_forces(),axis=1).max())
    before_energy=a.get_potential_energy()/len(a)
    assert abs(actual_before-row["max_force_eV_A"])<3e-5
    assert abs(before_energy-row["relaxed_energy_eV_atom"])<2e-5
    opt=LBFGS(FrechetCellFilter(a,exp_cell_factor=len(a)/2),logfile=None,maxstep=.07)
    success=opt.run(fmax=.0045,steps=data["max_steps"]-row["steps"])
    fmax=float(np.linalg.norm(a.get_forces(),axis=1).max())
    stress=a.get_stress()/units.GPa
    disp=a.get_scaled_positions(wrap=False)-original
    disp-=np.rint(disp)
    disp-=disp.mean(axis=0)
    motion=float(np.linalg.norm(disp@a.cell.array,axis=1).max())
    shape=projected(a.cell,spec["repeat"])
    passed=bool(success and fmax<=FMAX and max(abs(stress))<=STRESS_LIMIT_GPA)
    plausible=bool(shape["basal_edge_difference_pct"]<3 and shape["max_angle_deviation_deg"]<3 and
                   motion<.8 and max(abs(shape["a_A"]/4.-1),abs(shape["c_A"]/4.075-1))<.12)
    continuation={"previous_file":"original/"+target.name,"previous_sha256":sha(old),"worker_sha256":sha(__file__),
                  "source_model_hashes":lock["best_finetuned_hashes"],"before_Fmax_eV_A":actual_before,
                  "before_steps":row["steps"],"continuation_steps":opt.nsteps,"optimizer_fmax_eV_A":.0045,
                  "original_physical_fmax_eV_A":FMAX,"original_stress_GPa":STRESS_LIMIT_GPA}
    row.update(**shape,steps=row["steps"]+opt.nsteps,converged=passed,gamma_metric_plausible=plausible,
               max_force_eV_A=fmax,stress_tensile_GPa=stress.tolist(),max_internal_shift_A=motion,
               relaxed_cell_A=a.cell.array.tolist(),relaxed_fractional=a.get_scaled_positions().tolist(),
               relaxed_energy_eV_atom=float(a.get_potential_energy()/len(a)),continuation=continuation,
               elapsed_s=row["elapsed_s"]+time.monotonic()-start)
    assert passed and plausible
    data["continuation"]=continuation
    save(target,data)
    print(cid,passed,opt.nsteps,fmax,float(max(abs(stress))),flush=True)
if __name__=="__main__":
    main()
