"""Last read-only check against the scheduler, staged inputs and scientific plan."""
from collections import Counter
from pathlib import Path
import json
import subprocess

import worker
from cpu_overlap import CPU_ROOT, dispatch_jobs, verify_inputs, tags
from validate import sha


def verify():
    root=Path(__file__).resolve().parent
    manifest=json.loads((root/"manifest.json").read_text())
    preflight=json.loads((root/"preflight.json").read_text())
    assert sha(root/"manifest.json")==preflight["manifest_sha256"]
    assert manifest["block"]["dependency"]=="afterany:21050606"
    parent=subprocess.check_output(["sacct","-nPX","-j","21050606","-o","JobIDRaw,User,WorkDir%200"],text=True).strip()
    assert parent=="21050606|u2626|"+manifest["previous_block"]["workdir"]
    rows=manifest["rows"]
    assert rows[0]["split"]=="control" and len(rows)==27
    assert Counter(r["split"] for r in rows[1:])=={"train":20,"validation":4,"test":2}
    for r in rows:
        case=root/"cases"/r["id"]
        assert all(sha(case/f)==v for f,v in r["input_sha256"].items())
        assert tags((case/"INCAR").read_text())["ALGO"]=="NORMAL"
        if r["source"]:
            verify_inputs(CPU_ROOT/r["source"],case)
            if r.get("cpu_job"):
                assert r["cpu_job"] in dispatch_jobs(r["source"])
    assert worker.Progress.__init__.__defaults__==(3600,)
    print("Verified dependency, splits, source receipts, hourly reports and all inputs.")


if __name__=="__main__":
    verify()
