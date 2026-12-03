"""Stage a checksummed snapshot, then submit one CPU-only dependent postprocessing job."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY / "dpa4"))
from cluster import send, ssh


TARGET = "/home1/u3129/tialzr-20261201/analysis-after-dpa-01"
DEPENDENCY = "afterok:21035122:21035472:21035488"


def payload():
    paths = ["analysis/score_predictions.py","analysis/score_properties.py","analysis/plot_results.py",
             "gamma_lattice/score_gamma.py","gamma_lattice/spec.json","references/benchmark.json",
             "references/experimental_lattice.csv"]
    paths.extend("data/" + s + ".extxyz" for s in ("train","validation","test","legacy_test"))
    files = {p: STUDY / p for p in paths}
    files.update({"finalize.py": HERE / "finalize.py", "final.sbatch": HERE / "final.sbatch"})
    grace = STUDY / "grace/results"
    selected = json.loads((grace / "selection.json").read_bytes())["best_finetuned"]
    raw = [grace / "selection.json"]
    for name in ("pretrained", "finetuned"):
        raw.extend((grace / "predictions" / name).glob("*.jsonl.gz"))
    raw.extend((grace / "predictions" / selected).glob("validation*.jsonl.gz"))
    raw.extend((grace / "properties").glob("*-[0-9].json"))
    raw.extend((grace / "gamma_results").rglob("*.json"))
    files.update({"grace/" + p.relative_to(grace).as_posix(): p for p in raw})
    return files


def stage():
    hashes = send(payload(), TARGET)
    record = dict(target=TARGET, files=hashes, dependency=DEPENDENCY)
    (HERE / "staging.json").write_text(json.dumps(record, indent=2) + "\n")
    print(TARGET, len(hashes), "files verified")


def submit():
    staging = json.loads((HERE / "staging.json").read_bytes())
    assert staging["target"] == TARGET and staging["dependency"] == DEPENDENCY
    record = dict(target=TARGET, dependency=DEPENDENCY, cpus=1, memory="3G", walltime="00:12:00",
                  script_sha256=staging["files"]["final.sbatch"], created_utc=datetime.now(timezone.utc).isoformat())
    with (HERE / "submit-intent.json").open("x") as f:
        json.dump(record, f, indent=2)
    command = (f"set -eu; cd {shlex.quote(TARGET)}; test ! -e job.id; sha256sum --quiet --check payload.sha256; "
               f"sbatch --parsable --dependency={DEPENDENCY} --kill-on-invalid-dep=yes final.sbatch > job.id; cat job.id")
    response = ssh(command).decode().strip()
    verify_submission(response, record)


def verify_submission(response, record):
    job = response.split(";")[0]
    if not job.isdigit():
        raise RuntimeError(f"Unexpected Slurm response: {response!r}. Inspect job.id and sacct before retrying.")
    state = ssh(f"scontrol show job -o {job}").decode().strip()
    canonical = ssh(f"readlink -f {shlex.quote(TARGET)}").decode().strip()
    fields = dict(word.split("=",1) for word in state.split() if "=" in word)
    if (fields.get("JobId") != job or fields.get("JobName") != "tialzr-finalcpu"
            or fields.get("WorkDir") not in {TARGET,canonical} or not fields.get("UserId","").startswith("u3129(")):
        raise RuntimeError(f"Unexpected job identity: {state}")
    record.update(job_id=job, scheduler=state, expected_archive=TARGET + "/Ti-Al-Zr-comparison.zip")
    (HERE / "submission.json").write_text(json.dumps(record, indent=2) + "\n")
    print(job, state)


def recover():
    record = json.loads((HERE / "submit-intent.json").read_bytes())
    response = ssh(f"cat {shlex.quote(TARGET)}/job.id").decode().strip()
    verify_submission(response, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["stage", "submit", "recover"])
    action = parser.parse_args().action
    {"stage":stage, "submit":submit, "recover":recover}[action]()
