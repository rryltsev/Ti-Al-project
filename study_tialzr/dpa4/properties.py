"""Isolate per-phase domain errors and retain completed results across all references."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

import torch
from deepmd.calculator import DP
from evaluate import checksum
from run_properties import add_formation, dump, run_phase, AMPLITUDES
import run_properties


def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("acceptance",type=Path)
    p.add_argument("spec",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    assert args.model.suffix==".pt2" and os.environ["DP_TRITON_INFER"]=="2"
    assert os.environ["DP_TF32_INFER"]==os.environ["DP_AMP_INFER"]=="0"
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    acceptance=json.loads(args.acceptance.read_text())
    digest=checksum(args.model)
    assert acceptance["model_sha256"]==digest and acceptance["passed"]
    assert torch.cuda.device_count()==1 and acceptance["gpu"]==torch.cuda.get_device_name()
    calc=DP(model=str(args.model.resolve()))
    spec=json.loads(args.spec.read_text(encoding="utf-8-sig"))
    out={"reference_sha256":checksum(args.spec),"driver_sha256":checksum(run_properties.__file__),
         "model_sha256":digest,"amplitudes":AMPLITUDES,"phases":[],"errors":[]}
    consecutive=0
    for phase in spec["phases"]:
        started=time.monotonic()
        try:
            result=run_phase(phase,args.spec.parent,calc)
            consecutive=0
        except Exception as e:
            result={"id":phase["id"],"status":"error","exception":type(e).__name__,"message":str(e)}
            out["errors"].append(dict(result,traceback=traceback.format_exc()))
            consecutive+=1
        result["elapsed_s"]=time.monotonic()-started
        out["phases"].append(result)
        add_formation(spec,out["phases"])
        dump(args.out,out)
        print(phase["id"],result.get("status","computed"),round(result["elapsed_s"],1),flush=True)
        if consecutive>=3:
            raise RuntimeError("Three successive runtime failures; source exceptions recorded")


if __name__=="__main__":
    main()
