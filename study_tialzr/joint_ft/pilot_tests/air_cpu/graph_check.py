"""Accept converted Air on the original A100 panel and three physical cell sizes."""
import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
import zipfile

import numpy as np
import torch
from ase.io import read
from deepmd.calculator import DP
from evaluate import checksum, geometry_probes, prediction
from worker import residual, run_operations, write


ROOT = Path(__file__).resolve().parent


def frames():
    original = geometry_probes(ROOT/"acceptance-probes.extxyz")
    extra = []
    for name, size in (("mp-134",1),("mp-1953",2)):
        a=read(ROOT/f"references/structures/{name}.vasp",format="vasp")
        assert len(a)==size
        a.info["config_id"]="pilot/"+name
        extra.append(a)
    a=read(ROOT/"gamma/inputs.extxyz",index=0,format="extxyz")
    assert len(a)==256
    extra.append(a)
    return original+extra


class ProbeCalculator(DP):
    def calculate(self, atoms=None, properties=None, system_changes=None):
        print("forward", self.probe_label, "id", atoms.info["config_id"], "atoms", len(atoms),
              "properties", properties, flush=True)
        return super().calculate(atoms=atoms, properties=properties, system_changes=system_changes)


def one(model, a, label):
    # Re-fetch E/F/stress on every call, including consecutive identical geometries.
    model.reset()
    model.probe_label = label
    e,f,s=prediction(model,a)
    return dict(id=a.info["config_id"], n=len(a), e=e, f=f.tolist(), s=s.tolist())


def main(name, mode):
    ref=json.loads((ROOT/f"accepted/{name}-reference.json").read_bytes())
    accepted=json.loads((ROOT/f"accepted/{name}-acceptance.json").read_bytes())
    source=Path(ref["model"])
    if not accepted["passed"] or accepted["source_sha256"]!=checksum(source) or ref["sha256"]!=accepted["source_sha256"]:
        raise ValueError("Invalid checkpoint/A100 reference")
    if checksum(ROOT/"acceptance-probes.extxyz")!=ref["geometry_file_sha256"]:
        raise ValueError("Different probe geometries")
    required={"DEVICE":"cpu","CUDA_VISIBLE_DEVICES":"","DP_TRITON_INFER":"0" if mode=="native" else "2",
              "DP_CUDA_INFER":"0","DP_TF32_INFER":"0","DP_AMP_INFER":"0"}
    if any(os.environ.get(k)!=v for k,v in required.items()) or torch.cuda.is_available():
        raise ValueError("Unexpected inference device/flags")
    versions={k:version(k) for k in accepted["versions"]}
    if versions!=accepted["versions"]:
        raise ValueError("Runtime differs from A100 reference")
    all_frames=frames()
    for a, old in zip(all_frames[:len(ref["rows"])],ref["rows"],strict=True):
        if a.info["config_id"]!=old["id"]:
            raise ValueError("Original A100 probe order mismatch")
    native_file=Path(f"{name}-native.json")
    if mode=="native":
        model=ProbeCalculator(model=str(source))
        rows=[one(model,a,f"{name} native row {i+1}") for i,a in enumerate(all_frames)]
        write(native_file,dict(rows=rows,versions=versions,source_sha256=ref["sha256"],host=platform.node()))
        return
    native=json.loads(native_file.read_bytes())
    if native["host"]!=platform.node() or native["source_sha256"]!=ref["sha256"] or native["versions"]!=versions:
        raise ValueError("Different CPU native reference")
    model_path=Path(f"{name}-graph.pt2").resolve()
    with zipfile.ZipFile(model_path) as archive:
        md=json.loads(archive.read("model/extra/metadata.json"))
    if md.get("lower_input_kind")!="graph":
        raise ValueError(f"Unexpected converted ABI: {md.get('lower_input_kind')}")
    model=ProbeCalculator(model=str(model_path))
    results=[]
    exact=ref["rows"]
    for iteration in range(6):
        # Cross sizes on each iteration to verify reuse of the same AOT callable.
        for i,(a,cpu) in enumerate(zip(all_frames,native["rows"],strict=True)):
            row=one(model,a,f"{name} graph repeat {iteration+1} row {i+1}")
            if row["id"]!=cpu["id"] or len(a)!=cpu["n"]:
                raise ValueError("Wrong CPU native probe")
            comparisons={"cpu_export_vs_cpu_native":residual(row,cpu,len(a))}
            if i<len(exact):
                comparisons.update(cpu_export_vs_gpu_native=residual(row,exact[i],len(a)),
                                   cpu_native_vs_gpu_native=residual(cpu,exact[i],len(a)))
            results.append(dict(id=row["id"],n=len(a),repeat=iteration+1,comparisons=comparisons))
            print("residual", json.dumps(results[-1], allow_nan=False), flush=True)
        print(name,"completed probe repetition",iteration+1,flush=True)
    passed=all(np.isfinite(v) and v<=accepted["limits"][k] for row in results
               for errors in row["comparisons"].values() for k,v in errors.items())
    write(Path(f"{name}-warmup.json"),dict(passed=bool(passed),model_sha256=checksum(model_path),model=str(model_path),
          source_sha256=ref["sha256"],original_gpu_export=accepted["model_sha256"],original_acceptance_job=accepted["job"],
          cpu_host=platform.node(),model_target="cpu",freeze_triton_level=2,lower_input_kind="graph",
          exporter="dp convert-backend --atomic-virial: regular PT -> pt_expt AOTInductor",limits=accepted["limits"],
          versions=versions,flags=required,probes=results))
    if not passed:
        raise RuntimeError("Converted CPU export failed original physical tolerances")
    run_operations(name,model,model_path)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=("pretrained","finetuned"))
    p.add_argument("mode",choices=("native","accepted"))
    arg=p.parse_args()
    main(arg.name,arg.mode)
