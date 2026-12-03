"""Collect staged model predictions and property results, verify checksummed transfer."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import shlex
import tarfile
from remote import BASE, ROOT, remote

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["pretrained","all"])
    args=parser.parse_args()
    if args.stage=="pretrained":
        patterns=["predictions/pretrained/validation-*.jsonl.gz","predictions/pretrained/train-*.jsonl.gz","properties/pretrained-*.json","gamma_results/pretrained-*.json"]
    else:
        patterns=["predictions/*/*.jsonl.gz","properties/*-*.json","gamma_results/*.json","gamma_results/original/*.json","training.json","selection.json","encoder-training.json","encoder/progress.json","deployment/verification.json"]
    patterns+=["probe-results.json"]
    script="""import glob,hashlib,io,json,sys,tarfile
paths=sorted({p for pattern in PATTERNS for p in glob.glob(pattern)})
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as a:
 hashes={}
 for name in paths:
  with open(name,'rb') as f: blob=f.read()
  hashes[name]=hashlib.sha256(blob).hexdigest()
  meta=tarfile.TarInfo(name);meta.size=len(blob)
  a.addfile(meta,io.BytesIO(blob))
 buf=json.dumps(hashes).encode();meta=tarfile.TarInfo('transfer-sha256.json');meta.size=len(buf);a.addfile(meta,io.BytesIO(buf))
"""
    payload=script.replace("PATTERNS",repr(patterns)).encode()
    data=remote("cd "+ROOT+" && python3 -B -",payload)
    with tarfile.open(fileobj=io.BytesIO(data),mode="r:gz") as a:
        hashes=json.loads(a.extractfile("transfer-sha256.json").read())
        for name,digest in hashes.items():
            destination=(BASE/"results"/name).resolve()
            if not destination.is_relative_to((BASE/"results").resolve()):
                raise ValueError(name)
            b=a.extractfile(name).read()
            if hashlib.sha256(b).hexdigest()!=digest:
                raise ValueError(name)
            destination.parent.mkdir(parents=True,exist_ok=True)
            destination.write_bytes(b)
    print("Verified files",len(hashes))
if __name__=="__main__":
    main()
