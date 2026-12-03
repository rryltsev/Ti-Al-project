"""Continue a filtered-cell stop using the historical gamma continuation protocol."""
import json
from pathlib import Path
import shutil
import time

from ase import units
from ase.filters import FrechetCellFilter
from ase.io import iread
from ase.optimize import LBFGS
import numpy as np

from run_gamma import FMAX, STRESS_LIMIT_GPA, projected, sha


def continue_gamma(calculator, spec_path, out_path):
    spec_path, out_path = Path(spec_path), Path(out_path)
    data = json.loads(out_path.read_text())
    pending = [row for row in data["cases"]
               if not row["converged"] and row["steps"] < data["max_steps"]]
    if not pending:
        return
    spec = json.loads(spec_path.read_text())
    coords = spec_path.parent / spec["input_file"]
    if sha(coords) != spec["input_sha256"] or sha(spec_path) != data["spec_sha256"]:
        raise ValueError("Gamma inputs have changed since initial relaxation")
    original = out_path.with_name(out_path.stem + "-initial.json")
    if not original.exists():
        shutil.copyfile(out_path, original)
    inputs = {a.info["config_id"]: a for a in iread(coords, format="extxyz")}
    for row in pending:
        started = time.monotonic()
        a = inputs[row["id"]].copy()
        initial_scaled = a.get_scaled_positions(wrap=False)
        a.set_cell(row["relaxed_cell_A"], scale_atoms=False)
        a.set_scaled_positions(row["relaxed_fractional"])
        a.calc = calculator
        f_before = float(np.linalg.norm(a.get_forces(), axis=1).max())
        e_before = float(a.get_potential_energy()/len(a))
        if abs(f_before - row["max_force_eV_A"]) >= 3e-5 or abs(e_before - row["relaxed_energy_eV_atom"]) >= 2e-5:
            raise ValueError("Gamma continuation could not reproduce initial forces or energy")
        optimizer = LBFGS(FrechetCellFilter(a, exp_cell_factor=len(a)/2), logfile=None, maxstep=0.07)
        success = optimizer.run(fmax=0.0045, steps=data["max_steps"] - row["steps"])
        fmax = float(np.linalg.norm(a.get_forces(), axis=1).max())
        stress = a.get_stress() / units.GPa
        delta = a.get_scaled_positions(wrap=False) - initial_scaled
        delta -= np.rint(delta)
        delta -= delta.mean(axis=0)
        motion = float(np.linalg.norm(delta @ a.cell.array, axis=1).max())
        shape = projected(a.cell, spec["repeat"])
        if not np.isfinite([shape["a_A"], shape["c_A"], fmax, motion, *stress]).all():
            raise FloatingPointError("Nonfinite gamma continuation")
        passed = bool(success and fmax <= FMAX and np.max(np.abs(stress)) <= STRESS_LIMIT_GPA)
        plausible = bool(shape["basal_edge_difference_pct"] < 3 and shape["max_angle_deviation_deg"] < 3
                         and motion < 0.8 and max(abs(shape["a_A"]/4-1), abs(shape["c_A"]/4.075-1)) < 0.12)
        metadata = dict(previous_file=original.name, previous_sha256=sha(original), worker_sha256=sha(__file__),
                        source_model=data["model_id"], before_Fmax_eV_A=f_before, before_steps=row["steps"],
                        continuation_steps=optimizer.nsteps, optimizer_fmax_eV_A=0.0045,
                        original_physical_fmax_eV_A=FMAX, original_stress_GPa=STRESS_LIMIT_GPA)
        row.update(**shape, steps=row["steps"]+optimizer.nsteps, converged=passed,
                   gamma_metric_plausible=plausible, max_force_eV_A=fmax, stress_tensile_GPa=stress.tolist(),
                   max_internal_shift_A=motion, relaxed_cell_A=a.cell.array.tolist(),
                   relaxed_fractional=a.get_scaled_positions().tolist(),
                   relaxed_energy_eV_atom=float(a.get_potential_energy()/len(a)), continuation=metadata,
                   elapsed_s=row["elapsed_s"] + time.monotonic()-started)
        tmp = out_path.with_suffix(".partial")
        tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
        tmp.replace(out_path)
