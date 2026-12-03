"""Dispatch a validation-only GPU pass after training and verify its independently locked selection."""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE=Path(__file__).resolve().parent
JOINT=HERE.parents[1]
spec=importlib.util.spec_from_file_location("long_lora_train",HERE/"run.py")
workflow=importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)
shared=workflow.shared
RECORD=HERE/"validation"


def current_record():
    pointer=RECORD/"active.json"
    if pointer.is_file():
        name=json.loads(pointer.read_bytes())["directory"]
        assert name=="fixed-export-name"
        return RECORD/name
    return RECORD


def payload():
    train=json.loads((HERE/"submission.json").read_bytes())
    previous=JOINT/"dpa4_air/collected"
    old=json.loads((previous/"receipt.json").read_bytes())["files"]
    p={k:v for k,v in workflow.payload().items() if k in ("runtime.sh","data/train.extxyz","data/validation.extxyz","evaluate.py")}
    for key,src in (("original-validation.jsonl","results/pretrained-validation.jsonl"),("original-acceptance.json","results/pretrained-acceptance.json")):
        p[key]=(previous/src).read_bytes()
        assert shared.checksum(p[key])==old[src]
    p["score_holdout.py"]=(JOINT/"score_holdout.py").read_bytes()
    p["validate.py"]=(HERE/"validate.py").read_bytes()
    p["job.sbatch"]=(HERE/"validation.sbatch").read_bytes().replace(b"#SBATCH --nodes=1",f"#SBATCH --dependency=afterok:{train['job']}\n#SBATCH --nodes=1".encode())
    p["training-workdir.txt"]=(train["remote"]+"/job-"+train["job"]+"\n").encode()
    return p


def collect():
    sub=json.loads((current_record()/"submission.json").read_bytes())
    cwd=sub["remote"]+"/persist"
    job=sub["job"]
    status=shared.ssh(sub["host"],f"sacct -nPX -j {job} -o JobIDRaw,State,ExitCode").decode().splitlines()
    assert f"{job}|COMPLETED|0:0" in status
    pref="cd "+shlex.quote(cwd)+" && "
    raw=shared.ssh(sub["host"],pref+"test -s completed.txt && sha256sum --quiet -c results.sha256 && cat results.sha256")
    hashes={n:d for d,n in (r.split(None,1) for r in raw.decode().splitlines())}
    assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in hashes)
    out=RECORD/"collected"
    pick=json.loads(shared.ssh(sub["host"],pref+"cat selection.json"))
    assert len(pick["candidates"])==11 and {r["step"] for r in pick["candidates"]}==set(range(0,5001,500))
    best=min(pick["candidates"],key=lambda r:(r["F_group_RMSE_eV_A"],r["step"]))
    assert pick["winner"]==best and best["step"]==pick["selected"] and pick["n_validation"]==51
    for name,digest in hashes.items():
        # The 10 verified compiled archives remain in the Slurm result tree; keep the winner locally.
        if name.endswith("/adapted.pt2") and name!=f"{best['step']:04d}/adapted.pt2":
            continue
        dest=out/name
        if dest.is_file() and shared.checksum(dest.read_bytes())==digest:
            continue
        data=shared.ssh(sub["host"],pref+"cat "+shlex.quote(name))
        assert shared.checksum(data)==digest
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
    train=json.loads((HERE/"collected/receipt.json").read_bytes())["files"]
    args=[sys.executable,"-B",str(JOINT/"score_holdout.py"),str(JOINT/"data/validation.extxyz"),str(RECORD/"scores")]
    for cand in pick["candidates"]:
        step=cand["step"]
        if step:
            tag=f"{step:04d}"
            assert cand["model_sha256"]==hashes[tag+"/adapted.pt2"] and cand["source_sha256"]==train[f"milestones/{tag}/merged.pt"]
            assert json.loads((out/tag/"acceptance.json").read_bytes())["passed"]
            pred=out/tag/"validation.jsonl"
        else:
            pred=JOINT/"dpa4_air/collected/results/pretrained-validation.jsonl"
        assert cand["predictions_sha256"]==shared.checksum(pred.read_bytes())
        args.extend(["--prediction",f"step{step:04d}",str(pred)])
    subprocess.run(args,check=True)
    import csv
    with (RECORD/"scores/metrics.csv").open(encoding="utf-8") as src:
        overall={r["model"]:float(r["F_group_RMSE_eV_A"]) for r in csv.DictReader(src) if r["dimension"]=="all"}
    assert len(overall)==11
    for r in pick["candidates"]:
        assert abs(overall[f"step{r['step']:04d}"]-r["F_group_RMSE_eV_A"])<1e-12
    (out/"receipt.json").write_text(json.dumps(dict(job=job,workdir=cwd,slurm=status,files=hashes,
        locally_cached_winning_frozen=best["step"],selected=best),indent=2)+"\n")


def progress_scores():
    sys.path.insert(0,str(JOINT))
    from score_holdout import references,measure,summarize
    sub=json.loads((current_record()/"submission.json").read_bytes())
    pref="cd "+shlex.quote(sub["remote"]+"/persist")+" && "
    found=shared.ssh(sub["host"],pref+"find . -maxdepth 2 -name accepted.sha256 | sort").decode().splitlines()
    refs=references(JOINT/"data/validation.extxyz")
    scores={}
    for line in found:
        tag=Path(line).parent.name
        assert tag in {f"{i:04d}" for i in range(500,5001,500)}
        prefix=pref+"cd "+shlex.quote(tag)+" && "
        sha=shared.ssh(sub["host"],prefix+"sha256sum --quiet -c accepted.sha256 && cat accepted.sha256").decode().splitlines()
        sums={n:d for d,n in (r.split(None,1) for r in sha)}
        data=shared.ssh(sub["host"],prefix+"cat validation.jsonl")
        ac=json.loads(shared.ssh(sub["host"],prefix+"cat acceptance.json"))
        assert ac["passed"] and ac["model_sha256"]==sums["adapted.pt2"] and shared.checksum(data)==sums["validation.jsonl"]
        rows=[json.loads(r) for r in data.splitlines()]
        assert len(rows)==len(refs) and {r["config_id"] for r in rows}==refs.keys()
        scores[tag]=summarize([measure(refs[r["config_id"]],r) for r in rows])["F_group_RMSE_eV_A"]
    print(json.dumps(scores))


def collect_remaining_exports():
    sub=json.loads((current_record()/"submission.json").read_bytes())
    out=RECORD/"collected"
    receipt=json.loads((out/"receipt.json").read_bytes())
    assert receipt["job"]==sub["job"]
    files=receipt["files"]
    for step in range(500,5001,500):
        name=f"{step:04d}/adapted.pt2"
        path=out/name
        if path.exists() and shared.checksum(path.read_bytes())==files[name]:
            continue
        blob=shared.ssh(sub["host"],"cat "+shlex.quote(receipt["workdir"]+"/"+name))
        assert shared.checksum(blob)==files[name]
        path.write_bytes(blob)
    receipt["all_10_frozen_exports_cached_locally"]=True
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("submit","collect","progress","archive-exports"))
    p.add_argument("--account",choices=("u2626",),default="u2626")
    p.add_argument("--host",default="umt-u2626")
    p.add_argument("--remote",default="/misc/home6/u2626/tialzr-joint-v2-lora16-5000-val-20261203-01")
    p.add_argument("--when-complete",action="store_true")
    p.add_argument("--replace-cancelled-export-name",action="store_true")
    args=p.parse_args()
    if args.action=="submit":
        RECORD.mkdir(exist_ok=True)
        record=RECORD
        if args.replace_cancelled_export_name:
            old=json.loads((RECORD/"submission.json").read_bytes())
            assert old["job"]=="21040333" and args.remote!=old["remote"] and not (RECORD/"active.json").exists()
            status=shared.ssh(old["host"],"sacct -nPX -j 21040333 -o JobIDRaw,State,Elapsed").decode()
            assert "21040333|CANCELLED" in status and "|00:00:00" in status
            record=RECORD/"fixed-export-name"
            record.mkdir(exist_ok=True)
        shared.dispatch(args,record,payload())
        if args.replace_cancelled_export_name:
            (RECORD/"active.json").write_text(json.dumps(dict(directory=record.name,supersedes=old["job"],old_status=status.strip(),
                reason="Use supported adapted.pt2 basename for the Triton export."),indent=2)+"\n")
    elif args.action=="progress":
        progress_scores()
    elif args.action=="archive-exports":
        collect_remaining_exports()
    else:
        if args.when_complete:
            workflow.wait(current_record(),validation=True)
        collect()
