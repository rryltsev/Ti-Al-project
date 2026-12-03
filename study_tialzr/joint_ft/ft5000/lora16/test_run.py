"""Evaluate only the locked winner on the 87 held-out geometries."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
JOINT=HERE.parents[1]
spec=importlib.util.spec_from_file_location("long_lora_validate",HERE/"validate_run.py")
validation=importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)
shared=validation.shared
V=validation.RECORD/"collected"
R=HERE/"test"


def winner():
    receipt=json.loads((V/"receipt.json").read_bytes())
    lock=V/"selection.json"
    assert shared.checksum(lock.read_bytes())==receipt["files"]["selection.json"]
    selection=json.loads(lock.read_bytes())
    assert selection["winner"]==receipt["selected"]==min(selection["candidates"],key=lambda r:(r["F_group_RMSE_eV_A"],r["step"]))
    return selection["winner"],receipt


def package():
    chosen,receipt=winner()
    step=chosen["step"]
    if step:
        tag=f"{step:04d}"
        acceptance=V/tag/"acceptance.json"
        model=V/tag/"adapted.pt2"
        reference=V/tag/"runtime-reference.json"
        assert shared.checksum(reference.read_bytes())==receipt["files"][tag+"/runtime-reference.json"]
    else:
        old=JOINT/"dpa4_air/collected"
        model=old/"pretrained.pt2"
        acceptance=old/"results/pretrained-acceptance.json"
        reference=old/"results/pretrained-reference.json"
    accept=json.loads(acceptance.read_bytes())
    assert accept["passed"] and accept["model_sha256"]==shared.checksum(model.read_bytes())==chosen["model_sha256"]
    assert accept["source_sha256"]==chosen["source_sha256"]
    probe_file=JOINT/"data/train.extxyz"
    data_file=JOINT/"data/test.extxyz"
    manifest=json.loads((JOINT/"data/summary.json").read_bytes())["file_sha256"]
    assert all(manifest[p.name]==shared.checksum(p.read_bytes()) for p in (probe_file,data_file))
    return {"job.sbatch":(HERE/"test.sbatch").read_bytes(),"winner.pt2":model.read_bytes(),"acceptance.json":acceptance.read_bytes(),
            "reference.json":reference.read_bytes(),"selection.json":(V/"selection.json").read_bytes(),"data/train.extxyz":probe_file.read_bytes(),
            "data/test-geometry.extxyz":shared.geometry_only(data_file),"warmup.py":(HERE/"warmup.py").read_bytes(),
            "runtime.sh":(JOINT/"dpa4_air/runtime.sh").read_bytes(),"evaluate.py":(JOINT.parent/"dpa4/evaluate.py").read_bytes()}


def collect():
    chosen,receipt=winner()
    sub=json.loads((R/"submission.json").read_bytes())
    job=sub["job"]
    status=shared.ssh(sub["host"],f"sacct -nPX -j {job} -o JobIDRaw,State,ExitCode").decode().splitlines()
    assert f"{job}|COMPLETED|0:0" in status
    work=sub["remote"]+"/job-"+job
    prefix="cd "+shlex.quote(work)+" && "
    manifest=shared.ssh(sub["host"],prefix+"test -s completed.txt && sha256sum --quiet -c results.sha256 && cat results.sha256")
    hashes={n:d for d,n in (r.split(None,1) for r in manifest.decode().splitlines())}
    assert set(hashes)=={"warmup.json","test.jsonl","hardware.txt"}
    out=R/"collected"
    out.mkdir(parents=True,exist_ok=True)
    for n,d in hashes.items():
        data=shared.ssh(sub["host"],prefix+"cat "+shlex.quote(n))
        assert shared.checksum(data)==d
        (out/n).write_bytes(data)
    warmup=json.loads((out/"warmup.json").read_bytes())
    assert warmup["passed"] and warmup["selected"]==chosen["step"] and warmup["model_sha256"]==chosen["model_sha256"]
    assert len((out/"test.jsonl").read_bytes().splitlines())==87
    subprocess.run([sys.executable,"-B",str(JOINT/"score_holdout.py"),str(JOINT/"data/test.extxyz"),str(R/"scores"),
                    "--prediction",f"step{chosen['step']:04d}",str(out/"test.jsonl")],check=True)
    (out/"receipt.json").write_text(json.dumps(dict(job=job,workdir=work,slurm=status,files=hashes,winner=chosen,
        validation_sha256=receipt["files"]["selection.json"]),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("submit","collect"))
    p.add_argument("--account",choices=("u2626",),default="u2626")
    p.add_argument("--host",default="umt-u2626")
    p.add_argument("--remote",default="/misc/home6/u2626/tialzr-joint-v2-lora16-5000-test-20261203-01")
    p.add_argument("--when-validation-verified",action="store_true")
    args=p.parse_args()
    if args.action=="submit":
        R.mkdir(exist_ok=True)
        if args.when_validation_verified:
            while not (V/"receipt.json").is_file():
                time.sleep(30)
        shared.dispatch(args,R,package())
    else:
        collect()
