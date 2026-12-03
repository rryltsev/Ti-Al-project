"""Stage one immutable run, submit once, and verify the returned model and predictions."""
import argparse
import datetime
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile


LOCAL = Path(__file__).resolve().parent
PILOT = LOCAL.parents[1] / "dpa4"


def checksum(blob):
    return hashlib.sha256(blob).hexdigest()


def geometry_only(path):
    stripped = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            n = int(line)
            fields = dict(x.split("=", 1) for x in shlex.split(next(handle)) if "=" in x)
            if fields["Properties"] != "species:S:1:pos:R:3:forces:R:3":
                raise ValueError("Unrecognized extxyz schema")
            if fields["pbc"].split() != ["T", "T", "T"]:
                raise ValueError("Expected a periodic cell")
            stripped.extend([str(n), f'Lattice="{fields["Lattice"]}" Properties=species:S:1:pos:R:3 pbc="T T T" config_id="{fields["config_id"]}"'])
            stripped.extend(" ".join(next(handle).split()[:4]) for _ in range(n))
    return ("\n".join(stripped)+"\n").encode()


def ssh(host, cmd, payload=None):
    return subprocess.run(["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes",host,cmd],
                          input=payload,capture_output=True,check=True).stdout


def submit(args):
    data = LOCAL.parent / "data"
    summary = (data / "summary.json").read_bytes()
    expected = json.loads(summary)["file_sha256"]
    payload = {"data/summary.json": summary}
    for split in ("train", "validation", "test"):
        name = f"{split}.extxyz"
        raw = (data / name).read_bytes()
        if checksum(raw) != expected[name]:
            raise ValueError(f"Curated split digest differs from the curation manifest: {name}")
        if split != "test":
            payload[f"data/{name}"] = raw
    payload["data/test_geometry.extxyz"] = geometry_only(data / "test.extxyz")
    payload.update({n:(PILOT/n).read_bytes() for n in ("evaluate.py","lock_selection.py","neo_input.json")})
    payload.update({n:(LOCAL/n).read_bytes() for n in ("job.sbatch","train_joint.py","prepare_joint.py","runtime.sh")})
    dispatch(args, LOCAL, payload)


def dispatch(args, local, payload):
    """Stage and submit a named job. The caller supplies an inclusive byte payload."""
    local = Path(local)
    manifest = local / "submission.json"
    intent = local / "submit_intent.json"
    if manifest.exists() or intent.exists():
        raise RuntimeError("Existing run intent. Consult Slurm before retrying.")
    payload = payload.copy()
    for name in payload:
        if name.endswith((".sh",".sbatch",".py")):
            payload[name] = payload[name].replace(b"\r\n",b"\n")
    hashes = {name:checksum(blob) for name,blob in payload.items()}
    payload["payload.sha256"] = "".join(f"{v}  {k}\n" for k,v in hashes.items()).encode()
    pack = io.BytesIO()
    with tarfile.open(fileobj=pack,mode="w:gz") as tf:
        for name,body in payload.items():
            entry=tarfile.TarInfo(name)
            entry.size=len(body)
            entry.mode=0o600
            tf.addfile(entry,io.BytesIO(body))
    dest = shlex.quote(args.remote)
    receipt = dict(host=args.host,account=args.account,remote=args.remote,
                   created=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256=hashes)
    ssh(args.host,f'test "$(id -un)" = {args.account} && umask 077 && mkdir {dest} && cd {dest} && tar xzf - && sha256sum --quiet -c payload.sha256',pack.getvalue())
    intent.write_text(json.dumps(receipt,indent=2))
    jid = ssh(args.host, f"cd {dest} && sbatch --parsable job.sbatch").decode().strip().split(";")[0]
    if not jid.isdigit():
        raise ValueError(f"Could not parse Slurm job ID: {jid}")
    manifest.write_text(json.dumps(dict(receipt,job=jid),indent=2))
    print(jid)


def collect(local=LOCAL, triton_level=2):
    local = Path(local)
    receipt = json.loads((local/"submission.json").read_text())
    jid = receipt["job"]
    host = receipt["host"]
    work = shlex.quote(receipt["remote"] + "/job-" + jid)
    status = ssh(host,f"sacct -nPX -j {jid} -o JobIDRaw,State,ExitCode").decode()
    if f"{jid}|COMPLETED|0:0" not in status or not ssh(host,f"cd {work} && cat completed.txt").strip():
        raise RuntimeError("Training job has not completed successfully")
    hashes = {name:dig for dig,name in (line.split(None,1) for line in ssh(host,f"cd {work} && cat results.sha256").decode().splitlines())}
    names = list(hashes)+["lcurve.out","hardware.txt","train.log","source_counts.json","completed.txt"]
    out = local/"collected"
    out.mkdir(exist_ok=True)
    for name in names:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(name)
        p=out/name
        if name in hashes and p.is_file():
            with p.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == hashes[name]:
                    continue
        blob = ssh(host,f"cd {work} && cat "+shlex.quote(name))
        if name in hashes and checksum(blob)!=hashes[name]:
            raise ValueError(name)
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(blob)
    for model in ("pretrained","finetuned"):
        ac=json.loads((out/f"results/{model}-acceptance.json").read_text())
        assert ac["passed"] and ac["freeze_triton_level"]==triton_level
        if model=="finetuned":
            assert ac["model_sha256"]==hashes["adapted.pt2"] and ac["source_sha256"]==hashes["adapted.pt"]
        elif "pretrained.pt2" not in hashes:
            path = out/"pretrained.pt2"
            if not path.exists() or checksum(path.read_bytes()) != ac["model_sha256"]:
                blob = ssh(host, "cat "+shlex.quote(ac["model"]))
                if checksum(blob) != ac["model_sha256"]:
                    raise ValueError("Pretrained frozen export differs from acceptance")
                path.write_bytes(blob)
            hashes["pretrained.pt2"] = ac["model_sha256"]
    (out/"receipt.json").write_text(json.dumps(dict(job=jid,workdir=work,slurm=status.strip(),files=hashes),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="mode",required=True)
    s=sub.add_parser("submit")
    s.add_argument("account",choices=("u2626","u3129"))
    s.add_argument("host")
    s.add_argument("remote")
    sub.add_parser("collect")
    args=p.parse_args()
    if args.mode=="submit":
        submit(args)
    else:
        collect()
