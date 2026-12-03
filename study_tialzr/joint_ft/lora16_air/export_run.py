"""Stage the GPU acceptance job from the source receipt, then verify and score the export."""
import argparse
import io
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

LOCAL=Path(__file__).resolve().parent
JOINT=LOCAL.parent
RECORD=LOCAL/"export_record"
sys.path.insert(0,str(JOINT/"dpa4_air"))
import run as shared


def package():
    trained=LOCAL/"collected"
    receipt=json.loads((trained/"train-receipt.json").read_bytes())
    source=receipt["workdir"]+"/adapted.pt"
    vals={}
    full=JOINT/"dpa4_air/collected"
    base_receipt=json.loads((full/"receipt.json").read_bytes())
    data=JOINT/"data"
    summary=json.loads((data/"summary.json").read_bytes())
    packet={}
    for k in ("train","validation","test"):
        f=data/(k+".extxyz")
        assert shared.checksum(f.read_bytes())==summary["file_sha256"][f.name]
        if k!="test":
            packet["data/"+f.name]=f.read_bytes()
        else:
            packet["data/test_geometry.extxyz"]=shared.geometry_only(f)
    for name,k in (("pretrained","pretrained"),("full_finetuned","finetuned")):
        p=full/"results"/(k+"-validation.jsonl")
        accept=json.loads((full/"results"/(k+"-acceptance.json")).read_bytes())
        assert accept["passed"]
        assert shared.checksum(p.read_bytes())==base_receipt["files"]["results/"+p.name]
        vals[name]={"prediction_sha256":shared.checksum(p.read_bytes()),"model_sha256":accept["model_sha256"]}
        packet[name+"-validation.jsonl"]=p.read_bytes()
    packet["baselines.json"]=json.dumps(vals,indent=2).encode()
    packet["merged-reference.json"]=(trained/"merged-reference.json").read_bytes()
    assert shared.checksum(packet["merged-reference.json"])==receipt["files"]["merged-reference.json"]
    assert json.loads(packet["merged-reference.json"])["source_sha256"]==receipt["files"]["adapted.pt"]
    packet["export-source.json"]=json.dumps({"merged":source,"sha256":receipt["files"]["adapted.pt"],
                                             "training_job":receipt["job"]},indent=2).encode()
    for p in (LOCAL/"export_worker.py",JOINT/"score_holdout.py",JOINT/"dpa4_air/runtime.sh",JOINT.parent/"dpa4/evaluate.py"):
        packet[p.name]=p.read_bytes()
    packet["job.sbatch"]=(LOCAL/"export.sbatch").read_bytes()
    return packet


def collect():
    receipt=json.loads((RECORD/"submission.json").read_bytes())
    job=receipt["job"]
    work=receipt["remote"]+"/job-"+job
    slurm=shared.ssh(receipt["host"],f"sacct -nPX -j {job} -o JobIDRaw,State,ExitCode").decode().splitlines()
    assert f"{job}|COMPLETED|0:0" in slurm
    pref="cd "+shlex.quote(work)+" && "
    manifest=shared.ssh(receipt["host"],pref+"test -s completed.txt && sha256sum --quiet -c results.sha256 && cat results.sha256")
    hashes={n:d for d,n in (line.split(None,1) for line in manifest.decode().splitlines())}
    required={"adapted.pt2","results/selection.json","results/finetuned-validation.jsonl","results/finetuned-test.jsonl",
              "results/finetuned-reference.json","results/finetuned-acceptance.json"}
    assert required<=hashes.keys()
    assert all(not Path(k).is_absolute() and ".." not in Path(k).parts for k in hashes)
    archive=shared.ssh(receipt["host"],pref+"tar czf - "+" ".join(shlex.quote(n) for n in hashes))
    out=LOCAL/"collected"
    with tarfile.open(fileobj=io.BytesIO(archive),mode="r:gz") as tf:
        assert set(tf.getnames())==set(hashes)
        for name,digest in hashes.items():
            dest=out/("export-hardware.txt" if name=="hardware.txt" else name)
            data=tf.extractfile(name).read()
            assert shared.checksum(data)==digest
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(data)
    selection=json.loads((out/"results/selection.json").read_bytes())
    ac=json.loads((out/"results/finetuned-acceptance.json").read_bytes())
    train=json.loads((out/"train-receipt.json").read_bytes())
    assert ac["passed"] and ac["model_sha256"]==hashes["adapted.pt2"]==selection["candidate_sha256"]["lora16"]
    assert ac["source_sha256"]==train["files"]["adapted.pt"]
    hashes["export-hardware.txt"]=hashes.pop("hardware.txt")
    (out/"receipt.json").write_text(json.dumps(dict(job=job,workdir=work,slurm=slurm,
        training_job=train["job"],files={**train["files"],**hashes}),indent=2)+"\n")
    for split in ("validation","test"):
        args=[sys.executable,"-B",str(JOINT/"score_holdout.py"),str(JOINT/"data"/(split+".extxyz")),str(LOCAL/"scores"/split)]
        for name,prefix in (("pretrained","pretrained"),("full_finetuned","finetuned"),("lora16","finetuned")):
            model=out if name=="lora16" else JOINT/"dpa4_air/collected"
            args.extend(["--prediction",name,str(model/"results"/(prefix+"-"+split+".jsonl"))])
        subprocess.run(args,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("submit","collect","inspect"))
    parser.add_argument("--host",default="umt-u2626")
    parser.add_argument("--account",choices=("u2626",),default="u2626")
    parser.add_argument("--remote",default="/misc/home6/u2626/tialzr-joint-v2-lora16-air-gpu-export-20261203-01")
    parser.add_argument("--when-complete",action="store_true")
    args=parser.parse_args()
    if args.action=="collect":
        if args.when_complete:
            spec=importlib.util.spec_from_file_location("lora_training_run",LOCAL/"run.py")
            workflow=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(workflow)
            workflow.wait_for_completion(RECORD)
        collect()
    elif args.action=="inspect":
        print(json.dumps({n:shared.checksum(b) for n,b in package().items()},indent=2))
    else:
        RECORD.mkdir(exist_ok=True)
        shared.dispatch(args,RECORD,package())
