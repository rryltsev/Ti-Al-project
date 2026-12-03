"""Validate exports first, then compare frozen models on identical labelled configurations."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
import torch
from ase.io import read, iread
from deepmd.calculator import DP


def checksum(path):
    with open(path,"rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prediction(model, atoms):
    geometry = atoms.copy()
    geometry.calc = model
    e = float(geometry.get_potential_energy())
    f = geometry.get_forces(apply_constraint=False)
    s = geometry.get_stress(apply_constraint=False)
    if not all(np.isfinite(x).all() for x in (e,f,s)):
        raise ValueError("Nonfinite prediction")
    return e, f, s


def geometry_probes(source):
    frames = read(source,":",format="extxyz")
    zr = [a for a in frames if "Zr" in a.symbols]
    if not zr:
        raise ValueError("No Zr in training probes")
    def skew(a):
        lattice = a.cell.array
        metric = lattice @ lattice.T
        norm = np.sqrt(np.diag(metric))
        return np.max(np.abs(metric / norm[:,None] / norm[None,:] - np.eye(3)))
    probes = [zr[0], max(zr,key=skew), max(frames,key=lambda a:float(np.abs(a.get_stress()).max())),
              next((a for a in frames if len(set(a.symbols))==1), frames[0])]
    last = zr[0].copy()
    last.positions[0] += last.cell.array[0]
    last.info["config_id"] += "/pbc_image"
    return probes+[last]


def reference(args):
    assert str(args.model).endswith(".pt") and os.environ["DP_TRITON_INFER"] == "0"
    model = DP(model=str(args.model.resolve()))
    rows = []
    for a in geometry_probes(args.data):
        e,f,s = prediction(model,a)
        rows.append({"id":a.info["config_id"], "e":e,"f":f.tolist(),"s":s.tolist()})
    args.out.write_text(json.dumps({"model":str(args.model.resolve()), "sha256":checksum(args.model),
                                     "geometry_file_sha256":checksum(args.data),"gpu":torch.cuda.get_device_name(),
                                     "rows":rows},separators=(",",":"))+"\n")


def check(args):
    if not str(args.model).endswith(".pt2"):
        raise ValueError("Expected .pt2 export")
    native=json.loads(args.reference.read_text())
    assert native["geometry_file_sha256"]==checksum(args.data) and native["gpu"]==torch.cuda.get_device_name()
    assert checksum(native["model"])==native["sha256"]
    exported = DP(model=str(args.model.resolve()))
    limits = {"energy_eV_per_atom":1e-5, "force_max_eV_per_A":2e-4, "stress_max_eV_per_A3":1e-6}
    rows = []
    for a,p in zip(geometry_probes(args.data),native["rows"],strict=True):
        assert a.info["config_id"]==p["id"]
        q = prediction(exported, a)
        errors = dict(zip(limits,[abs(p["e"]-q[0])/len(a),np.max(np.abs(p["f"]-q[1])),np.max(np.abs(p["s"]-q[2]))]))
        rows.append({"id":a.info["config_id"],"errors":errors})
    result = {"passed":all(all(row["errors"][k] <= tol for k,tol in limits.items()) for row in rows),
              "model":str(args.model.resolve()), "model_sha256":checksum(args.model), "source":native["model"],
              "source_sha256":native["sha256"], "limits":limits,"rows":rows, "gpu":torch.cuda.get_device_name(),
              "versions":{k:importlib.metadata.version(k) for k in ["torch","deepmd-kit","ase"]},
              "freeze_triton_level":2,"job":os.environ["SLURM_JOB_ID"]}
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    if not result["passed"]:
        raise RuntimeError("export rejected, see "+str(args.out))


def evaluate(args):
    acceptance = json.loads(args.acceptance.read_text())
    if not (str(args.model).endswith(".pt2") and acceptance["passed"] and
            acceptance["model_sha256"]==checksum(args.model) and acceptance["gpu"]==torch.cuda.get_device_name()):
        raise ValueError("Unverified export")
    model = DP(model=str(args.model.resolve()))
    if args.action=="properties":
        from run_properties import benchmark
        benchmark(model, args.data, args.out)
        return
    with args.out.with_suffix(".tmp").open("w") as out:
        for a in iread(args.data,format="extxyz"):
            e,f,s = prediction(model,a)
            row={"config_id":a.info["config_id"],"energy_eV":e,"forces_eV_A":f.tolist(),"stress_eV_A3":s.tolist()}
            out.write(json.dumps(row,separators=(",",":"))+"\n")
    args.out.with_suffix(".tmp").replace(args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["reference","accept","predictions","properties"])
    p.add_argument("model", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--acceptance", type=Path)
    args=p.parse_args()
    assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name()
    assert os.environ["DP_TRITON_INFER"]==("0" if args.action=="reference" else "2") and all(os.environ[k]=="0" for k in ("DP_TF32_INFER","DP_AMP_INFER"))
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if args.action=="reference":
        reference(args)
    elif args.action=="accept":
        check(args)
    else:
        evaluate(args)
