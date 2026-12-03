"""Pinned TensorPotential model and reproducible ASE evaluation for Ti-Al-Zr."""
import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_NAME = "GRACE-2L-OMAT-large-ft-AM"
OFFICIAL = Path("/home6/u3129/CoCrNi/models/official_20261104")
SOURCE = OFFICIAL / "checkpoint" / MODEL_NAME
SAVED = OFFICIAL / "model" / MODEL_NAME
CHECKPOINT_HASHES = {
    "checkpoint.data-00000-of-00001": "5f5f45e805375493fe2490ec11a4cb1ad166275325931a7aaa86be9aafbfc0e1",
    "checkpoint.index": "0deeecbc6570e3b54711db63850ffe28ba5a5e2dbd2bce84ce55b1b594e1facc",
    "model.yaml": "f44c8c95d4c6b16ae3ca7885473dd6adc22dc4722b354a76ceb5e3291a41ca38",
}

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def save(path, obj):
    path=Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def verify_source():
    for name,digest in CHECKPOINT_HASHES.items():
        if sha(SOURCE/name) != digest:
            raise ValueError(f"Unexpected source checkpoint: {name}")

def native(prefix=None):
    import tensorflow as tf
    from tensorpotential import TensorPotential
    from tensorpotential.instructions.base import load_instructions
    verify_source()
    tf.config.experimental.enable_tensor_float_32_execution(False)
    pot=TensorPotential(potential=load_instructions(str(SOURCE/"model.yaml")),
                        param_dtype=tf.float32, jit_compile=False)
    pot.load_checkpoint(checkpoint_name=str(prefix or SOURCE/"checkpoint"),model_only=True,
                        expect_partial=True,assert_existing_objects_matched=True)
    return pot

def calculator(pot=None, jit=False):
    from tensorpotential.calculator import TPCalculator
    if pot is None:
        return TPCalculator(str(SAVED),enable_uq_if_available=False)
    pot.model.decorate_compute_function(jit_compile=jit)
    return TPCalculator(pot.model,enable_uq_if_available=False)

def predict(calc, atoms):
    from ase.calculators.calculator import all_changes
    calc.calculate(atoms, properties=["energy","forces","stress"], system_changes=all_changes)
    result=calc.results
    e=float(result["energy"])
    f=np.asarray(result["forces"]).astype(float)
    s=np.asarray(result["stress"]).astype(float)
    if not (np.isfinite(e) and np.isfinite(f).all() and np.isfinite(s).all()):
        raise ValueError("Nonfinite GRACE prediction")
    return e,f,s
