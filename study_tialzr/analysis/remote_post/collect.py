"""Fetch the compact result archive and verify its CRCs and scientific-file digests."""
import hashlib
import io
import json
import shlex
import sys
from pathlib import Path
from zipfile import ZipFile

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "dpa4"))
from cluster import ssh

run = json.loads((here / "submission.json").read_bytes())
job, target = run["job_id"], run["target"]
prefix = f"set -eu; test \"$(id -un)\" = u3129; cd {shlex.quote(target)}; "
state = ssh(f"sacct -X -j {job} -nP -o State,ExitCode").decode().strip()
source = (here / "recover_archive.py").read_bytes()
receipt = ssh(prefix + "sha256sum --quiet --check payload.sha256; /home6/u3129/mlip-research/envs/grace_ft_a100/bin/python -B -", source).decode().strip()
digest, name = receipt.split()
if name != "Ti-Al-Zr-comparison.zip":
    raise ValueError("Unexpected archive name")
data = ssh(prefix + "cat " + name)
if hashlib.sha256(data).hexdigest() != digest:
    raise ValueError("Download checksum differs from remote")
with ZipFile(io.BytesIO(data)) as zipped:
    manifest = json.loads(zipped.read("result_manifest.json"))
    if zipped.testzip() or manifest["job"] != job:
        raise ValueError("Failed archive integrity check")
    for path, expected in manifest["result_sha256"].items():
        if hashlib.sha256(zipped.read(path)).hexdigest() != expected:
            raise ValueError(f"Downloaded result digest mismatch: {path}")
    size = len(zipped.namelist())
out = here / "collected"
out.mkdir(exist_ok=True)
for path, data in [(out / name, data), (out / "comparison.complete", (receipt + "\n").encode())]:
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f"Previously collected file differs: {path}")
    path.write_bytes(data)
log = dict(job=job, scheduler_state=state, packaging_recovery="Clamp pre-1980 input mtimes to the ZIP format minimum; scientific outputs reused byte-for-byte",
           recovery_script_sha256=hashlib.sha256(source).hexdigest(), remote=target, sha256=digest, verified_members=size)
(out / "receipt.json").write_text(json.dumps(log,indent=2) + "\n",encoding="utf-8")
print(json.dumps(log))
