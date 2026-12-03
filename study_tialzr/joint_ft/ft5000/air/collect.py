"""Verify the full Air run and retrieve the selected model, restarts and validation data."""
import csv
import argparse
import io
import json
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOINT = HERE.parents[1]
sys.path.insert(0, str(JOINT / "dpa4_air"))
from run import checksum, ssh


def collect_training(record):
    sub = json.loads((record / "submission.json").read_bytes())
    job, host = sub["job"], sub["host"]
    work = sub["remote"] + "/job-" + job
    prefix = "cd " + shlex.quote(work) + " && test -s training-completed.txt && "
    files = ["input.json", "lcurve.out", "training_summary.json", "source_counts.json",
             "train.log", "hardware.txt", "training-completed.txt", "results/initial-equivalence.json"]
    raw = ssh(host, prefix + "sha256sum " + " ".join(files) + " checkpoints/model.ckpt-*.pt")
    hashes = dict(line.split(None, 1)[::-1] for line in raw.decode().splitlines())
    assert set(hashes) == set(files) | {f"checkpoints/model.ckpt-{s}.pt" for s in range(500, 5001, 500)}
    blob = ssh(host, prefix + "tar czf - " + " ".join(files))
    out = record / "training"
    out.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        if set(archive.getnames()) != set(files):
            raise ValueError("Training audit is incomplete")
        for name in files:
            data = archive.extractfile(name).read()
            assert checksum(data) == hashes[name]
            dest = out / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(data)
    summary = json.loads((out / "training_summary.json").read_bytes())
    cfg = json.loads((out / "input.json").read_bytes())
    old_cfg = json.loads((JOINT / "dpa4_air/collected/input.json").read_bytes())
    for c in (cfg, old_cfg):
        for s in ("training_data", "validation_data"):
            c["training"][s]["systems"] = [p.split("/")[-1] for p in c["training"][s]["systems"]]
    old_cfg["training"].update(numb_steps=5000, max_ckpt_keep=10)
    if cfg != old_cfg or summary["steps"] != 5000 or not json.loads((out / files[-1]).read_bytes())["passed"]:
        raise ValueError("Training provenance differs from the planned series")
    (out / "receipt.json").write_text(json.dumps(dict(job=job, workdir=work, steps=5000, files=hashes),
                                                  indent=2) + "\n", encoding="utf-8")
    print(f"Verified 5000 Air updates and 10 optimizer checkpoints from {job}")


def main(record):
    parent = json.loads((record / "submission.json").read_bytes())
    subfile = record / "assessment/submission.json"
    submission = json.loads(subfile.read_bytes()) if subfile.exists() else parent
    host, job = submission["host"], submission["job"]
    work = submission["remote"] + "/job-" + job
    prefix = "cd " + shlex.quote(work) + " && "
    status = ssh(host, f"sacct -nPX -j {job} -o JobIDRaw,State,ExitCode,Elapsed").decode().splitlines()
    if not any(line.startswith(f"{job}|COMPLETED|0:0|") for line in status):
        raise ValueError(f"Air has not completed successfully: {status}")
    header = ssh(host, prefix + "test -s completed.txt && sha256sum --quiet -c results.sha256 && cat results.sha256")
    extra = ("train.log", "completed.txt", "training-completed.txt", "source_counts.json", "results/initial-equivalence.json")
    supplemental = ssh(host, prefix + "sha256sum " + " ".join(extra))
    hashes = dict(line.split(None, 1)[::-1] for line in (header + supplemental).decode().splitlines())
    raw_selection = ssh(host, prefix + "cat results/selection.json")
    if checksum(raw_selection) != hashes["results/selection.json"]:
        raise ValueError("Selection digest mismatch")
    decision = json.loads(raw_selection)
    selected = int(decision["selected_step"])
    steps = list(range(500, 5001, 500))
    frozen_name = "adapted.pt2" if "results/500/adapted.pt2" in hashes else "model.pt2"
    if selected not in [0, *steps]:
        raise ValueError("Unexpected selected checkpoint")
    training_record = record / "training/receipt.json"
    if not training_record.is_file():
        collect_training(record)
    training = json.loads(training_record.read_bytes())
    checked_names = ["input.json", "lcurve.out", "training_summary.json"] + [
        f"checkpoints/model.ckpt-{step}.pt" for step in steps]
    if training["job"] != parent["job"] or any(hashes[n] != training["files"][n] for n in checked_names):
        raise ValueError("Weights or training provenance changed between fitting and validation")
    include = list(extra) + ["input.json", "lcurve.out", "hardware.txt", "training_summary.json",
                            "results/selection.json", "results/validation.csv", "results/selected-test.jsonl",
                            "checkpoints/model.ckpt-5000.pt"]
    for step in steps:
        for name in ("acceptance.json", "reference.json", "validation.jsonl"):
            include.append(f"results/{step}/{name}")
    if selected:
        include += [f"results/{selected}/{frozen_name}", f"checkpoints/model.ckpt-{selected}.pt"]
    out = record / "collected"
    out.mkdir(exist_ok=True)
    need = []
    for name in sorted(set(include)):
        path = out / name
        if not path.is_file() or checksum(path.read_bytes()) != hashes[name]:
            need.append(name)
    if need:
        blob = ssh(host, prefix + "tar czhf - " + " ".join(shlex.quote(n) for n in need))
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
            if set(archive.getnames()) != set(need):
                raise ValueError("Incomplete download")
            for name in need:
                data = archive.extractfile(name).read()
                if checksum(data) != hashes[name]:
                    raise ValueError(f"Download mismatch: {name}")
                path = out / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
    (out / "results.sha256").write_bytes(header)
    for step in steps:
        root = f"results/{step}"
        ac = json.loads((out / root / "acceptance.json").read_bytes())
        if not (ac["passed"] and ac["freeze_triton_level"] == 2 and
                ac["source_sha256"] == hashes[f"checkpoints/model.ckpt-{step}.pt"] and
                ac["model_sha256"] == hashes[root + "/" + frozen_name]):
            raise ValueError(f"Invalid acceptance at {step}")
    baseline = JOINT / "dpa4_air/collected/results/pretrained-validation.jsonl"
    args = [sys.executable, "-B", str(JOINT / "score_holdout.py"), str(JOINT / "data/validation.extxyz"),
            str(record / "scores/validation"), "--prediction", "0", str(baseline)]
    for step in steps:
        args.extend(["--prediction", str(step), str(out / f"results/{step}/validation.jsonl")])
    subprocess.run(args, check=True)
    with (record / "scores/validation/metrics.csv").open(encoding="utf-8") as f:
        scores = {int(r["model"]): float(r["F_group_RMSE_eV_A"]) for r in csv.DictReader(f)
                  if r["dimension"] == "all" and (r["frames"], r["groups"]) == ("51", "11")}
    if set(scores) != {0, *steps} or min(scores, key=scores.get) != selected:
        raise ValueError("Local validation-only selection differs from the locked choice")
    with (out / "results/validation.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if abs(float(r["F_group_RMSE_eV_A"]) - scores[int(r["step"])]) > 1e-12:
                raise ValueError("Local and remote scores differ")
    subprocess.run([sys.executable, "-B", str(JOINT / "score_holdout.py"), str(JOINT / "data/test.extxyz"),
                    str(record / "scores/test"), "--prediction", str(selected), str(out / "results/selected-test.jsonl")],
                   check=True)
    receipt = dict(job=job, training_job=parent["job"], host=host, workdir=work, slurm=status, selected_step=selected,
                   selected_model_sha256=decision["selected"]["model_sha256"],
                   files={n: hashes[n] for n in sorted(set(include))})
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(selected_step=selected, F_group_RMSE_eV_A=scores[selected])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training", action="store_true")
    p.add_argument("--record-dir", type=Path, default=HERE)
    args = p.parse_args()
    if args.training:
        collect_training(args.record_dir)
    else:
        main(args.record_dir)
