"""Stage and collect validation of the original DPA4C-Air step-500 checkpoint."""
import argparse
import csv
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile


HERE = Path(__file__).resolve().parent
JOINT = HERE.parents[2]
PREVIOUS = JOINT / "dpa4c_air"
sys.path.insert(0, str(JOINT / "dpa4_air"))
from run import checksum, dispatch, ssh


def package():
    old = json.loads((PREVIOUS / "submission.json").read_bytes())
    prior = json.loads((PREVIOUS / "collected/receipt.json").read_bytes())
    source = prior["workdir"] + "/checkpoints/model.ckpt-500.pt"
    digest = "d998f7575a2ce73962b6d04d1d77b308828330834d3ea89e86ec7796edd7befc"
    if prior["job"] != "21040188" or old["account"] != "u2626":
        raise ValueError("Incorrect upstream training run")
    files = {"score.py": PREVIOUS / "score.py", "evaluate_panel.py":
             JOINT.parent / "analysis/fm_pair_panel/dpa4c_run/evaluate_panel.py"}
    raw = {name: path.read_bytes() for name, path in files.items()}
    for name in ("train.extxyz", "validation.extxyz"):
        raw[name] = (JOINT / "data" / name).read_bytes()
    for name, body in raw.items():
        key = ("data/" + name) if name.endswith(".extxyz") else name
        if checksum(body.replace(b"\r\n", b"\n") if name.endswith(".py") else body) != old["sha256"][key]:
            raise ValueError("Mismatch with original payload: " + name)
    raw["runtime.sh"] = (
        'ACTIVATE=/misc/home4/u2626/SOFT/anaconda3/bin/activate\nENV=/home/u2626/.conda/envs/ase_deepmd_fit_dp4\n'
        'GCC=/home/u2626/.conda/envs/gcc15\nCHECKPOINT=' + shlex.quote(source) + '\nDIGEST=' + digest + '\n').encode()
    raw["source.sha256"] = f"{digest}  {source}\n".encode()
    raw["job.sbatch"] = (HERE/"job.sbatch").read_bytes()
    return raw


def collect():
    record = json.loads((HERE / "submission.json").read_bytes())
    host, job = record["host"], record["job"]
    remote = record["remote"] + "/job-" + job
    status = ssh(host, f"sacct -nPX -j {job} -o JobIDRaw,State,Elapsed,ExitCode,NodeList").decode().strip()
    if status.split("|")[1] != "COMPLETED" or status.split("|")[3] != "0:0":
        raise ValueError(status)
    cd = "cd " + shlex.quote(remote) + " && "
    lines = ssh(host, cd + "test -s completed.txt && sha256sum -c --quiet results.sha256 && cat results.sha256")
    hashes = {f: h for h, f in (row.split(None, 1) for row in lines.decode().splitlines())}
    expected = {"checkpoint-with-optimizer.pt", "native.pt", "step500.pt2", "freeze.log", "acceptance.json",
                "accept.log", "validation.jsonl", "validation.log", "hardware.txt"}
    if set(hashes) != expected:
        raise ValueError("Incomplete or unexpected result manifest")
    out = HERE / "collected"
    out.mkdir(exist_ok=True)
    blob = ssh(host, cd + "tar czf - " + " ".join(sorted(expected)))
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for member in tf:
            data = tf.extractfile(member).read()
            if member.name not in hashes or checksum(data) != hashes[member.name]:
                raise ValueError(member.name)
            (out / member.name).write_bytes(data)
    (out / "results.sha256").write_bytes(lines)
    rows = json.loads((out/"acceptance.json").read_bytes())
    upstream = json.loads((PREVIOUS/"collected/results/finetuned-acceptance.json").read_bytes())
    if not (rows["passed"] and rows["source_sha256"] == hashes["native.pt"] and
            rows["model_sha256"] == hashes["step500.pt2"] and rows["freeze_triton_level"] == 2 and
            all(rows[k] == upstream[k] for k in ("limits", "versions", "flags", "train_sha256")) and
            [p["config_id"] for p in rows["probes"]] == [p["config_id"] for p in upstream["probes"]]):
        raise ValueError("Export failed the original numerical/provenance acceptance")
    refs = JOINT / "data/validation.extxyz"
    old = PREVIOUS / "collected/results"
    archive = json.loads((PREVIOUS / "collected/receipt.json").read_bytes())
    cmd = [sys.executable, str(JOINT/"score_holdout.py"), str(refs), str(HERE/"metrics")]
    for label, path in (("step0", old/"pretrained-validation.jsonl"), ("step500", out/"validation.jsonl"),
                        ("step1000", old/"finetuned-validation.jsonl")):
        if path.parent == old and checksum(path.read_bytes()) != archive["files"]["results/"+path.name]:
            raise ValueError("Archived model predictions changed")
        cmd += ["--prediction", label, str(path)]
    subprocess.run(cmd, check=True)
    with (HERE/"metrics/metrics.csv").open(encoding="utf8") as f:
        cohort = [r for r in csv.DictReader(f) if r["dimension"] == "all"]
    if len(cohort) != 3 or any((r["frames"], r["groups"]) != ("51","11") for r in cohort):
        raise ValueError("Incomplete validation panel")
    endpoint = json.loads((old/"selection.json").read_text())["scores"]
    if abs(float(cohort[0]["F_group_RMSE_eV_A"])-endpoint["pretrained"]) > 1e-12 or abs(
            float(cohort[2]["F_group_RMSE_eV_A"])-endpoint["finetuned"]) > 1e-12:
        raise ValueError("Endpoint checks failed")
    audit = dict(job=job, upstream_job=archive["job"], step=500, workdir=remote, slurm=status,
                 files=hashes, validation_sha256=checksum(refs.read_bytes()),
                 scoring_script_sha256=checksum((JOINT/"score_holdout.py").read_bytes()), metrics=cohort)
    (out/"receipt.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(cohort, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("inspect", "submit", "collect"))
    args = parser.parse_args()
    if args.mode == "submit":
        args.host, args.account = "umt-u2626", "u2626"
        args.remote = "/misc/home6/u2626/tialzr-joint-val500-cair-20261203-01"
        dispatch(args, HERE, package())
    elif args.mode == "collect":
        collect()
    else:
        print(json.dumps({n: checksum(b) for n, b in package().items()}, indent=2))
