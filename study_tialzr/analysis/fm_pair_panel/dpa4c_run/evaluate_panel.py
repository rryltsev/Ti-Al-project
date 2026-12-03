"""Accept a frozen CPU DPA4C model against its checkpoint, then score the panel."""
import hashlib
import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from ase.io import iread
from deepmd.calculator import DP


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prediction(model, frame):
    atoms = frame.copy()
    atoms.calc = model
    result = (atoms.get_potential_energy(), atoms.get_forces(apply_constraint=False),
              atoms.get_stress(apply_constraint=False))
    if not all(np.all(np.isfinite(v)) for v in result):
        raise ValueError(f"Non-finite E/F/stress for {frame.info['config_id']}")
    return result


def probes(frames):
    probes_by_id = {}
    for el in ("Ti", "Al", "Zr", "Si"):
        group = [a for a in frames if el in a.get_chemical_symbols()]
        if group:
            sample = min(group, key=lambda a: len(a))
            probes_by_id[sample.info["config_id"]] = sample
    def skew(frame):
        cells = frame.cell.array / frame.cell.lengths()[:, None]
        return np.max(np.abs(cells @ cells.T - np.eye(3)))
    extra = max(frames, key=skew)
    probes_by_id[extra.info["config_id"]] = extra
    first = next(iter(probes_by_id.values())).copy()
    first.positions[0] += first.cell.array[1]
    first.info["config_id"] += "/periodic-image"
    probes_by_id[first.info["config_id"]] = first
    return list(probes_by_id.values())


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def main(native, frozen, source):
    limits = {"energy_eV_atom": 1.e-5, "force_eV_A": 2.e-4, "stress_eV_A3": 1.e-6}
    frames = list(iread(source, index=":"))
    ids = [f.info["config_id"] for f in frames]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Empty or duplicate input IDs")
    reference = DP(model=native)
    model = DP(model=frozen)
    rows = []
    for frame in probes(frames):
        pe,pf,ps = prediction(reference, frame)
        e,f,s = prediction(model, frame)
        err = {"energy_eV_atom": float(abs(e-pe)/len(frame)), "force_eV_A": float(np.max(np.abs(f-pf))),
               "stress_eV_A3": float(np.max(np.abs(s-ps)))}
        rows.append({"config_id": frame.info["config_id"], "errors": err})
    acceptance = {
        "passed": all(all(row["errors"][k] <= tol for k,tol in limits.items()) for row in rows),
        "tolerances_max_abs": limits, "probes": rows, "source_model": native, "checkpoint_sha256": digest(native),
        "export_sha256": digest(frozen), "input_sha256": digest(source), "versions":
        {k: version(k) for k in ("ase", "torch", "deepmd-kit")}, "platform": platform.platform(),
        "host": platform.node(), "device": "cpu", "slurm_job": os.environ["SLURM_JOB_ID"],
        "freeze_flags": {k:os.environ[k] for k in ("DP_TRITON_INFER","DP_CUDA_INFER","DP_TF32_INFER","DP_AMP_INFER")},
    }
    write_json("acceptance.json", acceptance)
    if not acceptance["passed"]:
        raise RuntimeError("Export failed the predeclared tolerances, stopping.")
    del reference
    with Path("predictions.jsonl.tmp").open("w", buffering=1) as out:
        for frame in frames:
            e,f,s = prediction(model,frame)
            out.write(json.dumps({"config_id":frame.info["config_id"], "energy_eV":float(e),
                                  "forces_eV_A":f.tolist(), "stress_eV_A3":s.tolist()},separators=(",",":"))+"\n")
    Path("predictions.jsonl.tmp").replace("predictions.jsonl")
    write_json("receipt.json", {**acceptance, "frame_count":len(frames),"predictions_sha256":digest("predictions.jsonl")})


if __name__ == "__main__":
    main(*sys.argv[1:])
