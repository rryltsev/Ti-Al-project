"""Submit the DPA4-Air 5000-step comparison to the selected UMT account."""
import argparse
import json
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOINT = HERE.parents[1]
FULL = JOINT / "dpa4_air"
sys.path.insert(0, str(FULL))
from run import checksum, dispatch, geometry_only


def package():
    data = JOINT / "data"
    manifest = json.loads((data / "summary.json").read_bytes())["file_sha256"]
    packet = {}
    for split in ("train", "validation", "test"):
        p = data / (split + ".extxyz")
        raw = p.read_bytes()
        if checksum(raw) != manifest[p.name]:
            raise ValueError(f"Split differs from frozen manifest: {p}")
        if split == "test":
            packet["data/test_geometry.extxyz"] = geometry_only(p)
        else:
            packet["data/" + p.name] = raw
    for p in (HERE / "job.sbatch", HERE / "select_checkpoint.py", FULL / "prepare_joint.py",
              FULL / "train_joint.py", FULL / "runtime.sh", JOINT / "score_holdout.py",
              JOINT.parent / "dpa4/evaluate.py", JOINT.parent / "dpa4/neo_input.json"):
        packet[p.name] = p.read_bytes()
    receipt = json.loads((FULL / "collected/receipt.json").read_bytes())["files"]
    for name in ("pretrained-validation.jsonl", "pretrained-acceptance.json"):
        raw = (FULL / "collected/results" / name).read_bytes()
        if checksum(raw) != receipt["results/" + name]:
            raise ValueError(f"Archived baseline changed: {name}")
        packet[name] = raw
    return packet


def assess_saved(args, payload):
    parent = json.loads((args.record_dir / "submission.json").read_bytes())
    job = parent["job"]
    assert job.isdecimal() and parent["account"] == args.account and parent["host"] == args.host
    for name in ("data/train.extxyz", "data/validation.extxyz", "data/test_geometry.extxyz",
                 "pretrained-validation.jsonl", "pretrained-acceptance.json"):
        assert checksum(payload[name]) == parent["sha256"][name]
    parent_work = parent["remote"] + "/job-" + job
    parts = payload["job.sbatch"].decode().replace("\r\n", "\n")
    activation, rest = parts.split('python "$R/prepare_joint.py"', 1)
    _, validation = rest.split("date -Is > training-completed.txt\n", 1)
    resume = [
        "W=" + shlex.quote(parent_work), 'test -s "$W/training-completed.txt"',
        'test ! -f "$W/completed.txt"',
        "python - \"$W\" <<'PY'",
        "import json, sys", "from pathlib import Path", "path = Path(sys.argv[1])",
        "assert json.loads((path/'training_summary.json').read_bytes())['steps'] == 5000",
        "assert all((path/f'checkpoints/model.ckpt-{i}.pt').stat().st_size > 0 for i in range(500,5001,500))",
        "PY",
        'ln -s "$W/checkpoints" checkpoints',
        'for name in adapted.pt lcurve.out train.log source_counts.json input.json training_summary.json training-completed.txt; do ln -s "$W/$name" "$name"; done',
        'ln -s "$W/results/initial-equivalence.json" results/initial-equivalence.json',
    ]
    activation = activation.replace("#SBATCH --job-name=tialzr-air-5k",
                                    f"#SBATCH --job-name=tialzr-air-5k-val\n#SBATCH --dependency=afternotok:{job}")
    payload["job.sbatch"] = (activation + "\n".join(resume) + "\n" + validation).encode()
    args.remote = parent["remote"] + "-assess"
    record = args.record_dir / "assessment"
    record.mkdir(exist_ok=True)
    (record / "job.sbatch").write_bytes(payload["job.sbatch"])
    dispatch(args, record, payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("inspect", "submit", "assess"))
    p.add_argument("--host", default="umt-u2626")
    p.add_argument("--account", choices=["u2626"], default="u2626")
    p.add_argument("--remote", default="/misc/home6/u2626/tialzr-v2-5000-air-20261203-02")
    p.add_argument("--record-dir", type=Path, default=HERE, help="Local receipts for this run")
    args = p.parse_args()
    payload = package()
    if args.action == "submit":
        args.record_dir.mkdir(exist_ok=True, parents=True)
        dispatch(args, args.record_dir, payload)
    elif args.action == "assess":
        assess_saved(args, payload)
    else:
        print(json.dumps({k: checksum(v) for k, v in payload.items()}, indent=2))
