"""Submit and retrieve the two retrospective A100 validation evaluations."""
import argparse
import csv
import io
import json
import shlex
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOINT = HERE.parents[1]
sys.path.insert(0, str(JOINT / "dpa4_air"))
from run import checksum, dispatch, ssh

DATA = {"train": "b22d8e527fe260bba28e59d12a199e1192770fb4677aa1a30f67024607d3bb0a",
        "validation": "38051209f11b4d540764eeb65b40f9274f579c113e618e97020279d8136fd588"}
MODELS = {"air": "57eff58448b52eb9435ff54344d333c231654a05f3d89808160a36acf3ab6605",
          "lora16": "ec933c824d87d2e85a525d3ee7bb74d9c0fe8cf8da71334cc18b17947f784c78"}
PROOF = JOINT / "lora16_air" / "verify-resume"


def package():
    payload = {"job.sbatch": (HERE / "air_job.sbatch").read_bytes(),
               "evaluate.py": (JOINT.parent / "dpa4/evaluate.py").read_bytes(),
               "runtime.sh": (JOINT / "dpa4_air/runtime.sh").read_bytes(),
               "score_holdout.py": (JOINT / "score_holdout.py").read_bytes()}
    for name, digest in DATA.items():
        data = (JOINT / "data" / (name + ".extxyz")).read_bytes()
        assert checksum(data) == digest
        payload["data/" + name + ".extxyz"] = data
    restore = json.loads((PROOF / "restore-verified.json").read_text())
    assert restore["passed"] and restore["completed_updates"] == 500 and restore["applied_updates"] == 0
    assert len(json.loads((PROOF / "restart-equivalence.json").read_text())["checks"]) >= 5
    for name, digest in json.loads((PROOF / "receipt.json").read_text())["files"].items():
        raw = (PROOF / name).read_bytes()
        assert checksum(raw) == digest
        payload["proof/" + name] = raw
    return payload


def collect_scored_dense(record):
    """Hand the finished dense panel to the joint plot while LoRA is still compiling."""
    manifest = json.loads((record / "submission.json").read_text())
    job, host = manifest["job"], manifest["host"]
    work = shlex.quote(manifest["remote"] + "/job-" + job + "/air")
    names = ("acceptance.json", "validation.jsonl", "score/metrics.csv",
             "score/frames.csv", "score/input_sha256.json")
    command = " ".join(names)
    listed = ssh(host, f"cd {work} && test -s score/input_sha256.json && sha256sum {command} adapted.pt2")
    digests = dict(line.split(maxsplit=1)[::-1] for line in listed.decode().splitlines())
    blob = ssh(host, f"cd {work} && tar czf - {command}")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        assert set(tf.getnames()) == set(names)
        data = {name: tf.extractfile(name).read() for name in names}
    assert all(checksum(value) == digests[name] for name, value in data.items())
    acceptance = json.loads(data["acceptance.json"])
    assert acceptance["passed"] and acceptance["source_sha256"] == MODELS["air"]
    assert acceptance["model_sha256"] == digests["adapted.pt2"]
    assert acceptance["freeze_triton_level"] == 2 and "A100" in acceptance["gpu"]
    refs_sha = json.loads(data["score/input_sha256.json"])
    assert refs_sha == {"validation.extxyz": DATA["validation"], "air": digests["validation.jsonl"]}
    ids = [json.loads(row)["config_id"] for row in data["validation.jsonl"].splitlines()]
    assert len(ids) == len(set(ids)) == 51
    for name, value in data.items():
        target = HERE / "air" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(value)
    (HERE / "air/partial-receipt.json").write_text(json.dumps(dict(job=job, files=digests), indent=2))
    print(next(row for row in csv.DictReader(io.StringIO(data["score/metrics.csv"].decode()))
               if row["dimension"] == "all"))


def collect(record):
    manifest = json.loads((record / "submission.json").read_text())
    job = manifest["job"]
    host = manifest["host"]
    status = ssh(host, f"sacct -nPX -j {job} -o JobIDRaw,State,ExitCode").decode().splitlines()
    assert f"{job}|COMPLETED|0:0" in status, status
    work = shlex.quote(manifest["remote"] + "/job-" + job)
    roots = ("air", "lora16")
    files = ("adapted.pt2", "reference.json", "acceptance.json", "validation.jsonl",
             "score/metrics.csv", "score/frames.csv", "score/input_sha256.json", "freeze.log")
    names = [f"{name}/{filename}" for name in roots for filename in files]
    names.extend(["source.sha256", "results.sha256", "hardware.txt"])
    raw = ssh(host, f"cd {work} && test -s completed.txt && sha256sum --quiet -c results.sha256 && tar czf - {' '.join(names)}")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        assert set(tf.getnames()) == set(names)
        content = {name: tf.extractfile(name).read() for name in names}
    verified = dict(line.split(maxsplit=1)[::-1] for line in content["results.sha256"].decode().splitlines())
    for name in names:
        if name != "results.sha256":
            assert checksum(content[name]) == verified[name]
    for model in roots:
        base = model + "/"
        acceptance = json.loads(content[base + "acceptance.json"])
        pred = content[base + "validation.jsonl"]
        ids = [json.loads(row)["config_id"] for row in pred.splitlines()]
        assert len(set(ids)) == len(ids) == 51
        assert acceptance["passed"] and acceptance["source_sha256"] == MODELS[model]
        assert acceptance["freeze_triton_level"] == 2 and "A100" in acceptance["gpu"]
        assert acceptance["model_sha256"] == verified[base + "adapted.pt2"]
        score_hash = json.loads(content[base + "score/input_sha256.json"])
        assert score_hash["validation.extxyz"] == DATA["validation"] and score_hash[model] == checksum(pred)
        all_rows = [x for x in csv.DictReader(io.StringIO(content[base + "score/metrics.csv"].decode()))
                    if x["dimension"] == "all"]
        assert len(all_rows) == 1 and int(all_rows[0]["frames"]) == 51
        print(model, all_rows[0])
    for name, blob in content.items():
        filename = HERE / name
        filename.parent.mkdir(exist_ok=True, parents=True)
        filename.write_bytes(blob)
    (HERE / "air-receipt.json").write_text(json.dumps(dict(job=job, host=host, workdir=work,
        slurm=status, native_sha256=MODELS, export_sha256={m: verified[m + "/adapted.pt2"] for m in roots},
        lora_merge_verification=json.loads((PROOF / "receipt.json").read_text()),
        data_sha256=DATA, files=verified), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("submit", "collect", "collect-air", "check"))
    parser.add_argument("--account", choices=("u2626",), default="u2626")
    parser.add_argument("--host", default="umt-u2626")
    parser.add_argument("--remote", default="/misc/home6/u2626/tialzr-air-lora-validation500-20261203-01")
    parser.add_argument("--record", type=Path, default=HERE)
    args = parser.parse_args()
    if args.mode == "collect":
        collect(args.record)
    elif args.mode == "collect-air":
        collect_scored_dense(args.record)
    elif args.mode == "submit":
        args.record.mkdir(exist_ok=True)
        dispatch(args, args.record, package())
    else:
        print("SHA-verified payload:", len(package()), "files")
