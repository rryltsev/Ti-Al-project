"""Evaluate the pinned GRACE SavedModel on geometry-only ASE frames."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import ase
from ase.calculators.calculator import all_changes
from ase.io import iread
import numpy as np
import tensorflow as tf
from tensorpotential.calculator import TPCalculator


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(calculator, source, output):
    ids = set()
    temporary = output.with_suffix(".partial")
    with temporary.open("w") as stream:
        for atoms in iread(source, index=":", format="extxyz"):
            key = atoms.info["config_id"]
            if key in ids:
                raise ValueError(f"Duplicate ID {key}")
            ids.add(key)
            calculator.calculate(atoms, properties=["energy", "forces", "stress"], system_changes=all_changes)
            prediction = calculator.results
            energy = float(prediction["energy"])
            forces = np.asarray(prediction["forces"], dtype=float)
            stress = np.asarray(prediction["stress"], dtype=float)
            if forces.shape != (len(atoms), 3) or stress.shape != (6,):
                raise ValueError(f"Unexpected output shape {key}")
            row = {"config_id": key, "energy_eV": energy, "forces_eV_A": forces.tolist(),
                   "stress_eV_A3": stress.tolist()}
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            if len(ids) % 10 == 0:
                stream.flush()
                print(source, len(ids), flush=True)
    temporary.rename(output)
    return {"frames": len(ids), "input_sha256": sha256(source), "output_sha256": sha256(output)}


if __name__ == "__main__":
    model = Path("/misc/home6/u2626/ml_models/grace/GRACE-2L-OMAT-large-ft-AM")
    files = {str(p.relative_to(model)): sha256(p) for p in sorted(model.rglob("*")) if p.is_file()}
    if files["variables/variables.data-00000-of-00001"] != "d306edde04df43324400635c33dceba823fdbc4b213bd110138296ab30f25dbb":
        raise ValueError("Unexpected GRACE weights")
    if files["saved_model.pb"] != "ffa77525438ba558fb91317ca509bf917946caa2a4e6b6e122370f9b59eb13ce":
        raise ValueError("Unexpected GRACE graph")
    calculator = TPCalculator(str(model), enable_uq_if_available=False)
    result = {"model": str(model), "model_sha256": files, "tensorflow": tf.__version__, "ase": ase.__version__,
              "python": sys.version, "host": platform.node(), "job": os.environ["SLURM_JOB_ID"],
              "outputs": {}}
    for arg in sys.argv[1:]:
        source = Path(arg)
        output = source.with_suffix(".jsonl")
        result["outputs"][output.name] = score(calculator, source, output)
    Path("results.json").write_text(json.dumps(result, indent=2))
