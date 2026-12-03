"""Submit a single dependent evaluator for all retained C-Air weights."""
import argparse
import json
from pathlib import Path
import shlex
import sys


HERE = Path(__file__).resolve().parent
JOINT = HERE.parents[1]
sys.path.insert(0, str(JOINT/"dpa4_air"))
from run import checksum, dispatch, geometry_only


def package():
    train = json.loads((HERE/"submission.json").read_bytes())
    old = JOINT/"dpa4c_air"
    previous = json.loads((old/"collected/receipt.json").read_bytes())["files"]
    data = {n: (HERE/n).read_bytes() for n in ("runtime.sh","check_series.sh","choose.py")}
    for name in ("train.extxyz","validation.extxyz"):
        data[name] = (JOINT/"data"/name).read_bytes()
        if checksum(data[name]) != train["sha256"][name]:
            raise ValueError(name)
    test = JOINT/"data/test.extxyz"
    dh = json.loads((JOINT/"data/summary.json").read_bytes())["file_sha256"]
    if checksum(test.read_bytes()) != dh[test.name]:
        raise ValueError("Test extent changed")
    data["test-geometry.extxyz"] = geometry_only(test)
    for name in ("pretrained-validation.jsonl","pretrained-test.jsonl","pretrained-acceptance.json","selection.json"):
        body = (old/"collected/results"/name).read_bytes()
        if checksum(body) != previous["results/"+name]:
            raise ValueError("Changed parent output")
        target = name if name!="selection.json" else "parent-selection.json"
        data["archives/"+target] = body
    data["score.py"] = (old/"score.py").read_bytes()
    data["score_holdout.py"] = (JOINT/"score_holdout.py").read_bytes()
    data["evaluate_panel.py"] = (JOINT.parent/"analysis/fm_pair_panel/dpa4c_run/evaluate_panel.py").read_bytes()
    raw = (HERE/"assess.sbatch").read_text(encoding="utf8").splitlines(keepends=True)
    raw.insert(1, "#SBATCH --dependency=afterok:"+train["job"]+"\n")
    data["job.sbatch"] = "".join(raw).encode()
    work = train["remote"]+"/job-"+train["job"]
    data["training.sh"] = ("TRAIN="+shlex.quote(work)+"\n").encode()
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("inspect","submit"))
    args=parser.parse_args()
    args.account, args.host = "u2626","umt-u2626"
    args.remote="/misc/home6/u2626/tialzr-ft5000-cair-checkpoints-20261203-02"
    payload=package()
    local=HERE/"assessment"/"safe-basename"
    if args.mode=="submit":
        local.mkdir(exist_ok=True)
        dispatch(args,local,payload)
    else:
        print(json.dumps({n:checksum(b) for n,b in payload.items()},indent=2))
