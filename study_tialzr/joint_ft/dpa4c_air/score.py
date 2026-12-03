"""Validate CPU exports on train geometries and score the two locked panels."""
import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

from ase.io import iread
from deepmd.calculator import DP
from evaluate_panel import digest, prediction, probes


def accept(checkpoint, model_path, train, output):
    frames = list(iread(train, format="extxyz"))
    checks = {a.info["config_id"]: a for a in probes(frames)}
    for domain in sorted({a.info["domain"] for a in frames}):
        sample = min((a for a in frames if a.info["domain"] == domain), key=len)
        checks[sample.info["config_id"]] = sample
    source = DP(model=str(checkpoint))
    model = DP(model=str(model_path))
    limits = dict(energy_eV_atom=1e-5, force_eV_A=2e-4, stress_eV_A3=1e-6)
    rows = []
    for cid, frame in checks.items():
        pe, pf, ps = prediction(source, frame)
        e, f, s = prediction(model, frame)
        errors = dict(energy_eV_atom=float(abs(e-pe)/len(frame)),
                      force_eV_A=float(abs(f-pf).max()), stress_eV_A3=float(abs(s-ps).max()))
        rows.append(dict(config_id=cid, errors=errors))
    passed = all(row["errors"][k] <= tol for row in rows for k,tol in limits.items())
    output.write_text(json.dumps(dict(
        passed=passed, source_sha256=digest(checkpoint), model_sha256=digest(model_path),
        source=str(checkpoint), model=str(model_path), train_sha256=digest(train),
        limits=limits, probes=rows, device="cpu", host=platform.node(),
        machine=platform.machine(), job=os.environ["SLURM_JOB_ID"], freeze_triton_level=2,
        versions={k: version(k) for k in ("torch", "ase", "deepmd-kit")},
        flags={k: os.environ[k] for k in ("DP_TRITON_INFER","DP_CUDA_INFER","DP_TF32_INFER","DP_AMP_INFER")},
    ), indent=2) + "\n")
    if not passed:
        raise RuntimeError(f"CPU export failed E/F/stress equivalence, see {output}")


def score(model_path, acceptance, data, output):
    record = json.loads(acceptance.read_bytes())
    if not record["passed"] or digest(model_path) != record["model_sha256"] or record["host"] != platform.node():
        raise ValueError("Exact export has not been accepted on this CPU node")
    model = DP(model=str(model_path))
    ids = set()
    tmp = output.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for frame in iread(data, format="extxyz"):
            cid = frame.info["config_id"]
            if cid in ids:
                raise ValueError(f"Duplicate configuration {cid}")
            ids.add(cid)
            e, f, s = prediction(model, frame)
            row = dict(config_id=cid, energy_eV=float(e), forces_eV_A=f.tolist(), stress_eV_A3=s.tolist())
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    if not ids:
        raise ValueError("Empty prediction panel")
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("accept")
    for key in ("checkpoint", "model", "data", "output"):
        check.add_argument(key, type=Path)
    predict = sub.add_parser("score")
    for key in ("model", "acceptance", "data", "output"):
        predict.add_argument(key, type=Path)
    args = parser.parse_args()
    flags = {"DP_TRITON_INFER":"2","DP_CUDA_INFER":"0","DP_TF32_INFER":"0","DP_AMP_INFER":"0",
             "CUDA_VISIBLE_DEVICES":""}
    if args.model.suffix != ".pt2" or any(os.environ.get(k) != v for k,v in flags.items()):
        raise ValueError("Expected project CPU .pt2 settings")
    if args.action == "accept":
        accept(args.checkpoint.resolve(), args.model.resolve(), args.data, args.output)
    else:
        score(args.model.resolve(), args.acceptance, args.data, args.output)
