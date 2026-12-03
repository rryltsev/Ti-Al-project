"""Reuse an accepted native/CPU pair on its original node under an independent pilot receipt."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


reuse, candidate, ckpt = sys.argv[1:]
work=Path(json.loads(Path(reuse).read_bytes())["path"])
record=json.loads((work/f"{candidate}-warmup.json").read_bytes())
frozen=work/(candidate+".pt2")
native=work/(candidate+"-native.json")
if (not record["passed"] or record["cpu_host"]!=platform.node()
        or record["source_sha256"]!=sha(Path(ckpt)) or record["model_sha256"]!=sha(frozen)):
    raise ValueError("Upstream CPU export acceptance mismatch")
ref=json.loads(native.read_bytes())
if ref["source_sha256"]!=record["source_sha256"] or ref["host"]!=record["cpu_host"]:
    raise ValueError("CPU native reference mismatch")
for source in (native, frozen):
    tmp=Path(source.name+".building")
    shutil.copyfile(source,tmp)
    tmp.replace(source.name)
