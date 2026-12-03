"""Stage, submit once, and collect the Ti-Al-Zr Neo pilot on the selected UMT account."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import tarfile
from datetime import datetime, timezone

LOCAL=Path(__file__).resolve().parent
STUDY=LOCAL.parent
REMOTE="/home6/u3129/tialzr-study/dpa4-neo-20261201-01"
SCRIPTS=["prepare.py","neo_input.json","train.py","evaluate.py","lock_selection.py","job.sbatch"]


def ssh(cmd,payload=None):
    config=Path(os.environ.get("TIAL_UMT_CONFIG",STUDY.parents[1]/"MLIP-research/configs")).resolve()
    known=(config/"known_hosts").as_posix()
    args=["ssh","-F",str(config/"ssh_config"),"-o",'UserKnownHostsFile="'+known+'"',
          "-o","StrictHostKeyChecking=yes","-o","BatchMode=yes","-o","IdentitiesOnly=yes",
          "-i",str(Path(os.environ["USERPROFILE"])/".ssh/id_ed25519_mlip_umt"),"mlip-umt",cmd]
    return subprocess.run(args,input=payload,stdout=subprocess.PIPE,check=True).stdout


def send(files,dest):
    contents={name:p.read_bytes() for name,p in files.items()}
    sums={n:hashlib.sha256(b).hexdigest() for n,b in contents.items()}
    contents["payload.sha256"]="".join(f"{v}  {k}\n" for k,v in sorted(sums.items())).encode()
    pack=io.BytesIO()
    with tarfile.open(fileobj=pack,mode="w:gz") as tar:
        for name,blob in contents.items():
            info=tarfile.TarInfo(name)
            info.size=len(blob)
            info.mode=0o600
            tar.addfile(info,io.BytesIO(blob))
    parent=shlex.quote(str(PurePosixPath(dest).parent))
    cmd=f"set -eu; test \"$(id -un)\" = u3129; umask 077; mkdir -p {parent}; mkdir {shlex.quote(dest)}; cd {shlex.quote(dest)}; tar xzf -; sha256sum --quiet --check payload.sha256"
    ssh(cmd,pack.getvalue())
    return sums


def stage():
    files={name:LOCAL/name for name in SCRIPTS}
    files.update({"data/"+name+".extxyz":STUDY/"data"/(name+".extxyz") for name in ("train","validation","test")})
    property_driver=STUDY/"properties/run_properties.py"
    benchmark=STUDY/"references/benchmark.json"
    if property_driver.exists() and benchmark.exists():
        files["run_properties.py"]=property_driver
        files["references/benchmark.json"]=benchmark
        for phase in json.loads(benchmark.read_text(encoding="utf-8"))["phases"]:
            rel=Path(phase["structure_file"])
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Unexpected benchmark structure path")
            files["references/"+rel.as_posix()]=benchmark.parent/rel
    if any(not p.is_file() or p.stat().st_size==0 for p in files.values()):
        raise RuntimeError("Payload incomplete: "+str([str(p) for p in files.values() if not p.is_file() or p.stat().st_size==0]))
    receipt={"account":"u3129","target":REMOTE,"files":send(files,REMOTE)}
    (LOCAL/"staging.json").write_text(json.dumps(receipt,indent=2)+"\n")


def submit():
    receipt=json.loads((LOCAL/"staging.json").read_text())
    assert receipt["target"]==REMOTE
    intent=LOCAL/"submit-intent.json"
    with intent.open("x") as fp:
        json.dump({"created":datetime.now(timezone.utc).isoformat(),"target":REMOTE,
                   "job":"tialzr-neo","resource":"1 A100, 4 CPU, 24 GiB, up to 2 h","script_sha256":receipt["files"]["job.sbatch"]},fp,indent=2)
    output=ssh(f"set -eu; cd {REMOTE}; test ! -e job.id; sha256sum --quiet --check payload.sha256; jid=$(sbatch --parsable job.sbatch); printf '%s\\n' \"$jid\" | tee job.id").decode().strip()
    if not output.split(";")[0].isdigit():
        raise RuntimeError("Unexpected submission output, reconcile Slurm + job.id: "+output)
    (LOCAL/"submission.json").write_text(json.dumps({"job_id":output.split(";")[0],"target":REMOTE,
        "submitted":datetime.now(timezone.utc).isoformat()},indent=2)+"\n")
    print(output)


def submit_extension(kind,subfolder,script,files):
    job=json.loads((LOCAL/"submission.json").read_text())["job_id"]
    assert job.isdigit()
    dest=REMOTE+"/"+subfolder
    filesums=send(files,dest)
    intent={"parent_job_id":job,"dependency":"afterok:"+job,"target":dest,"files":filesums}
    with (LOCAL/(kind+"-intent.json")).open("x") as fp:
        json.dump(intent,fp,indent=2)
    output=ssh(f"set -eu; cd {dest}; test ! -e job.id; sha256sum --quiet --check payload.sha256; jid=$(sbatch --parsable --dependency=afterok:{job} --kill-on-invalid-dep=yes {script} {job}); printf '%s\\n' \"$jid\" | tee job.id").decode().strip()
    assert output.split(";")[0].isdigit()
    (LOCAL/(kind+"-submission.json")).write_text(json.dumps({"job_id":output.split(";")[0],**intent},indent=2))
    print(output)


def properties():
    staging=json.loads((LOCAL/"staging.json").read_text())
    assert "run_properties.py" not in staging["files"]
    s=STUDY/"references/benchmark.json"
    paths={r["structure_file"] for r in json.loads(s.read_text(encoding="utf-8-sig"))["phases"]}
    assert all(Path(n).parent.as_posix()=="structures" for n in paths)
    files={"references/"+n: s.parent/n for n in paths}
    files.update({"properties.py":LOCAL/"properties.py","properties.sbatch":LOCAL/"properties.sbatch",
                  "evaluate.py":LOCAL/"evaluate.py","run_properties.py":STUDY/"properties/run_properties.py",
                  "references/benchmark.json":s,"legacy_test.extxyz":STUDY/"data/legacy_test.extxyz"})
    submit_extension("properties","external-01","properties.sbatch",files)


def gamma():
    files={n:STUDY/"gamma_lattice"/n for n in ("spec.json","inputs.extxyz","run_gamma.py")}
    files.update({n:LOCAL/n for n in ("gamma.py","gamma.sbatch","evaluate.py")})
    submit_extension("gamma","gamma-01","gamma.sbatch",files)


def status():
    job=json.loads((LOCAL/"submission.json").read_text())["job_id"]
    assert job.isdigit()
    print(ssh(f"cd {REMOTE}; date -Is; sacct -j {job} -X -o JobID,State,ExitCode,Elapsed,Start,NodeList -P; squeue -j {job} -h -o '%T %M %R'; tail -n 8 execution-{job}/stages.log 2>/dev/null || true; tail -n 4 slurm-{job}.out 2>/dev/null || true").decode())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["stage","submit","status","properties","gamma"])
    act=parser.parse_args().action
    {"stage":stage,"submit":submit,"status":status,"properties":properties,"gamma":gamma}[act]()
