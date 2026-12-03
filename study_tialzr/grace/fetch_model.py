"""Retrieve the accepted deployment bundle from the selected UMT account."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from remote import BASE,ROOT,SSH,remote

def main():
    record=json.loads(remote("cd "+ROOT+" && cat deployment/verification.json"))
    assert record["status"]=="accepted"
    target=BASE/"results/deployment/Ti-Al-Zr-GRACE-finetuned.tar.gz"
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix(".partial")
    with tmp.open("wb") as stream:
        subprocess.run(SSH+["cd "+ROOT+" && cat deployment/Ti-Al-Zr-GRACE-finetuned.tar.gz"],
                       check=True,stdout=stream)
    assert tmp.stat().st_size==record["bundle_bytes"]
    with tmp.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==record["bundle_sha256"]
    with tarfile.open(tmp,"r:gz") as archive:
        for name,digest in record["checkpoint_hashes"].items():
            assert hashlib.file_digest(archive.extractfile("checkpoint/"+name),"sha256").hexdigest()==digest
        for name,digest in record["savedmodel_files"].items():
            assert hashlib.file_digest(archive.extractfile("saved_model/"+name),"sha256").hexdigest()==digest
    tmp.replace(target)
    print(target,record["bundle_bytes"],record["bundle_sha256"])

if __name__=="__main__":
    main()
