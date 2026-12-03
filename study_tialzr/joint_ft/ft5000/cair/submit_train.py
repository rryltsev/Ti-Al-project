"""Stage one C-Air training run, with no held-out test inputs."""
import argparse
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
JOINT = HERE.parents[1]
PREVIOUS = JOINT / "dpa4c_air"
sys.path.insert(0, str(JOINT / "dpa4_air"))
from run import checksum, dispatch


def build():
    original = json.loads((PREVIOUS/"submission.json").read_bytes())
    prior = json.loads((PREVIOUS/"collected/receipt.json").read_bytes())
    files = {n: (HERE/n).read_bytes() for n in ("job.sbatch", "runtime.sh", "prepare.py", "train.py")}
    files["prepare_joint.py"] = (JOINT/"dpa4_air/prepare_joint.py").read_bytes()
    files["baseline-input.json"] = (PREVIOUS/"collected/input.json").read_bytes()
    if prior["files"]["input.json"] != checksum(files["baseline-input.json"]):
        raise ValueError("Parent training recipe has changed")
    for name in ("train.extxyz", "validation.extxyz"):
        raw = (JOINT/"data"/name).read_bytes()
        if original["sha256"]["data/" + name] != checksum(raw):
            raise ValueError("Original data changed")
        files[name] = raw
    src = json.loads((PREVIOUS/"collected/results/pretrained-acceptance.json").read_bytes())
    files["original.sha256"] = f"{src['source_sha256']}  {src['source']}\n".encode()
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("inspect", "submit"))
    a = parser.parse_args()
    a.account, a.host = "u2626", "umt-u2626"
    a.remote = "/misc/home6/u2626/tialzr-joint-ft5000-cair-20261203-01"
    data = build()
    if a.mode == "submit":
        dispatch(a, HERE, data)
    else:
        print(json.dumps({k: checksum(v) for k,v in data.items()}, indent=2))
