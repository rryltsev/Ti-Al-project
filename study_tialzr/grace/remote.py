"""Stage and submit this experiment under the selected u3129 SSH profile."""
from pathlib import Path
import argparse
import datetime
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import tarfile

BASE = Path(__file__).resolve().parent
ROOT = Path("/home1/u3129/tialzr-20261201/grace").as_posix()
CONFIG = BASE.parents[2]/"MLIP-research"/"configs"
KEY = Path(os.environ["USERPROFILE"])/".ssh/id_ed25519_mlip_umt"
SSH = ["ssh","-F",str(CONFIG/"ssh_config"),"-o",'UserKnownHostsFile="'+(CONFIG/"known_hosts").as_posix()+'"',"-o","IdentitiesOnly=yes","-o","BatchMode=yes","-i",str(KEY),"mlip-umt"]

def remote(cmd, stdin=None):
    return subprocess.run(SSH+["set -e; umask 077; " + cmd],input=stdin,capture_output=True,check=True).stdout

def main():
    p=argparse.ArgumentParser()
    subs=p.add_subparsers(dest="op",required=True)
    stage=subs.add_parser("stage")
    stage.add_argument("paths",nargs="+")
    submit=subs.add_parser("submit")
    submit.add_argument("script")
    submit.add_argument("--dependency")
    submit.add_argument("--attempt",type=int,default=1)
    read=subs.add_parser("read")
    read.add_argument("name")
    args=p.parse_args()
    if args.op=="stage":
        buf=io.BytesIO()
        hashes={}
        with tarfile.open(fileobj=buf,mode="w:gz") as tf:
            for name in args.paths:
                target=BASE/name
                data=BASE.parent/"data"
                refs=BASE.parent/"references"
                if str(name).startswith("data/"):
                    target=data/Path(name).name
                if name.startswith("references/"):
                    target=BASE.parent/name
                if name.startswith("gamma_lattice/"):
                    target=BASE.parent/name
                if name=="run_properties.py":
                    target=BASE.parent/"properties"/name
                if target.parent not in (BASE,data,refs,refs/"structures",BASE.parent/"properties",BASE.parent/"gamma_lattice") or not target.is_file() or ".." in Path(name).parts:
                    raise ValueError(name)
                hashes[name]=hashlib.sha256(target.read_bytes()).hexdigest()
                tf.add(target,arcname=name)
        check="".join(v+"  "+k+"\n" for k,v in hashes.items())
        cmd="mkdir -p "+ROOT+" && cd "+ROOT+" && tar xzf - && printf %s "+shlex.quote(check)+" | sha256sum -c"
        print(remote(cmd,buf.getvalue()).decode())
    if args.op=="submit":
        name=args.script
        if not re.fullmatch(r"[a-z_0-9.-]+\.sbatch",name):
            raise ValueError(name)
        retry="" if args.attempt==1 else "-attempt"+str(args.attempt)
        record=BASE/("submission-"+name+retry+".json")
        if record.exists():
            raise ValueError("Submission intent exists, inspect queue before any retry: "+name)
        data={"script":name,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"directory":ROOT,"state":"SUBMITTING","sha256":hashlib.sha256((BASE/name).read_bytes()).hexdigest()}
        record.write_text(json.dumps(data,indent=2))
        dep=""
        if args.dependency:
            if not re.fullmatch(r"afterok:[0-9:]+",args.dependency):
                raise ValueError(args.dependency)
            dep=" --dependency="+args.dependency
        result=remote("cd "+ROOT+" && sbatch --parsable"+dep+" "+name).decode().strip()
        job=result.split(";")[0]
        if not job.isdigit():
            raise ValueError(result)
        data.update(job_id=job,state="SUBMITTED")
        record.write_text(json.dumps(data,indent=2)+"\n")
        print(job)
    if args.op=="read":
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+",args.name):
            raise ValueError(args.name)
        (BASE/args.name).write_bytes(remote("cd "+ROOT+" && cat "+args.name))

if __name__ == "__main__":
    main()
