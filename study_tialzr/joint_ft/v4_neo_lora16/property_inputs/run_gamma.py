"""Fixed-occupation, zero-external-stress relaxations of experimental gamma compositions."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from ase import units
from ase.filters import FrechetCellFilter
from ase.io import iread
from ase.optimize import LBFGS


FMAX = 0.006  # eV/A on ions and filtered-cell degrees of freedom
STRESS_LIMIT_GPA = 0.10
STEP_LIMIT = 160


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def projected(cell, repeat):
    v1, v2, _ = cell.array
    area = np.linalg.norm(np.cross(v1, v2))
    a = np.sqrt(area) / repeat
    c = abs(cell.volume) / area / repeat
    l1, l2, l3 = cell.lengths() / repeat
    angles = cell.angles()
    return dict(a_A=float(a), c_A=float(c), c_over_a=float(c/a),
                edge_lengths_A=[l1,l2,l3], angles_deg=angles.tolist(),
                basal_edge_difference_pct=float(100 * abs(l1-l2) / a),
                max_angle_deviation_deg=float(np.max(np.abs(angles - 90))))


def relax(atoms, calculator, repeat):
    atoms = atoms.copy()
    original_s = atoms.get_scaled_positions(wrap=False)
    atoms.calc = calculator
    filtered = FrechetCellFilter(atoms, exp_cell_factor=len(atoms)/2)
    opt = LBFGS(filtered, logfile=None, maxstep=0.07)
    success = bool(opt.run(fmax=FMAX, steps=STEP_LIMIT))
    fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    stress = atoms.get_stress() / units.GPa
    displacement = atoms.get_scaled_positions(wrap=False) - original_s
    displacement -= np.rint(displacement)
    displacement -= np.mean(displacement, axis=0)
    max_motion = float(np.linalg.norm(displacement @ atoms.cell.array, axis=1).max())
    shape = projected(atoms.cell, repeat)
    if not np.isfinite([shape["a_A"], shape["c_A"], fmax, max_motion, *stress]).all():
        raise FloatingPointError("Nonfinite cell, stress or forces")
    converged = bool(success and fmax <= FMAX and np.abs(stress).max() <= STRESS_LIMIT_GPA)
    # Distortion diagnostics for mapping a triclinic disordered cell onto the gamma metric.
    plausible = bool(shape["basal_edge_difference_pct"] < 3 and
                     shape["max_angle_deviation_deg"] < 3 and max_motion < 0.8 and
                     max(abs(shape["a_A"]/4.-1), abs(shape["c_A"]/4.075-1)) < 0.12)
    return dict(**shape, steps=int(opt.nsteps), converged=converged, gamma_metric_plausible=plausible,
                max_force_eV_A=fmax, stress_tensile_GPa=stress.tolist(), max_internal_shift_A=max_motion,
                relaxed_cell_A=atoms.cell.array.tolist(), relaxed_fractional=atoms.get_scaled_positions().tolist(),
                relaxed_energy_eV_atom=float(atoms.get_potential_energy()/len(atoms)))


def benchmark(calculator, spec_path, output_path, model_id, ids=None):
    """Run all cases, or an explicit list of case IDs. Retain completed cases on a retry."""
    spec_path, target = Path(spec_path), Path(output_path)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    coords = spec_path.parent / spec["input_file"]
    if sha(coords) != spec["input_sha256"]:
        raise ValueError(f"Input digest mismatch: {coords}")
    frames = {a.info["config_id"]: a for a in iread(coords, format="extxyz")}
    cases = {c["id"]: c for c in spec["cases"]}
    expected = list(cases) if ids is None else list(ids)
    if set(frames) != set(cases) or len(expected) != len(set(expected)) or set(expected) - set(cases):
        raise ValueError("Unexpected or duplicate gamma case IDs")
    signature = dict(spec_sha256=sha(spec_path), driver_sha256=sha(__file__), model_id=str(model_id),
                     case_ids=expected)
    output = dict(**signature, cases=[], fmax_eV_A=FMAX, stress_limit_GPa=STRESS_LIMIT_GPA,
                  max_steps=STEP_LIMIT, optimizer="ASE LBFGS, full FrechetCellFilter, cell factor N/2")
    if target.exists():
        previous = json.loads(target.read_text(encoding="utf-8"))
        if any(previous.get(k) != v for k,v in signature.items()):
            raise ValueError(f"Incompatible previous gamma results: {target}")
        output["cases"] = previous["cases"]
    completed = {c["id"] for c in output["cases"]}
    target.parent.mkdir(parents=True, exist_ok=True)
    for cid in expected:
        if cid in completed:
            continue
        started = time.monotonic()
        row = relax(frames[cid], calculator, spec["repeat"])
        row.update(cases[cid], elapsed_s=time.monotonic()-started)
        output["cases"].append(row)
        tmp = target.with_name(target.name + ".partial")
        tmp.write_text(json.dumps(output, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(target)
        print("gamma", cid, row["converged"], row["steps"], round(row["elapsed_s"], 1), flush=True)
    return output
