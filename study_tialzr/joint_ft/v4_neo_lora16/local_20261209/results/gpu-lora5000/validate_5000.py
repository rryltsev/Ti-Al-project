import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

import evaluate_neo as eval_neo
import run_local

package = run_local.PACKAGE
work = (package / "runs/gpu-cu128-lora5000").resolve()
old = package / "runs/gpu-cu128-lora1000"
mirror = Path("/mnt/c/SCIENCE/CURRENT/Ti-Al-X/tialzr-v4-setup/gpu-lora5000")
cache = work / "cache"
train = work / "training"
validation_sha = eval_neo.SPLITS["validation"][2]
def read(path):
    return json.loads(path.read_bytes())

def copy_verified(source, relative):
    dest = mirror / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".copying")
    copyfile(source, tmp)
    if run_local.sha(source) != run_local.sha(tmp):
        raise ValueError(f"Copy mismatch: {source}")
    tmp.replace(dest)

def check_report(path, expected_model_sha):
    record = read(path)
    pred = path.with_suffix(".jsonl")
    assert record["model_sha256"] == expected_model_sha
    assert record["dataset_sha256"] == validation_sha and record["predictions_sha256"] == run_local.sha(pred)
    prediction_rows = [json.loads(line) for line in pred.read_bytes().splitlines()]
    recalculated = eval_neo.metrics(prediction_rows)
    assert len({row["id"] for row in prediction_rows}) == 58
    for metric, counts in {"force_eV_A": (58, 13), "energy_meV_atom": (26, 8), "stress_GPa": (26, 8)}.items():
        expected = record["metrics"][metric]
        assert (expected["nframes"], expected["ngroups"]) == counts
        assert np.isclose(recalculated[metric]["group_rmse"],expected["group_rmse"],rtol=1e-12,atol=1e-14)
    return dict(energy=record["metrics"]["energy_meV_atom"]["group_rmse"],
                force=record["metrics"]["force_eV_A"]["group_rmse"],
                stress=record["metrics"]["stress_GPa"]["group_rmse"])

def report_row(label, step, learning_rate, metric_values):
    return dict(run=label,step=step,learning_rate=learning_rate,
                force_rmse_eV_A=metric_values["force"],energy_rmse_meV_atom=metric_values["energy"],
                stress_rmse_GPa=metric_values["stress"])

def save_table(rows):
    path = mirror / "validation-rmse.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)

torch.set_num_threads(1)
run_local.verify()
run_local.manifest_check(train,train/"results.sha256")
summary = read(train/"training-summary.json")
assert (summary["steps"],summary["rank"],summary["alpha"],summary["batch_size"],summary["seed"],summary["threads"],summary["frozen_changed"]) == (5000,16,16,1,20261207,8,0)
assert all(read(train / f"{name}-equivalence.json")["passed"] for name in ("initial","final"))
assert np.loadtxt(train/"lcurve.out")[-1,0]==5000
for part in ("input.json","training-summary.json","lcurve.out","train.log","adapted.pt","adapter.pt","final-equivalence.json","initial-equivalence.json","parameters.json","source_counts.json","results.sha256","completed.txt","checkpoints/model.ckpt-5000.pt"):
    source=train/part
    copy_verified(source,source.relative_to(work))
for name in ("run.json","train_5000.py","validate_5000.py","freeze_5000.py"):
    copy_verified(work/name,Path(name))

old_lock = read(old/"selection/selection.json")
rows = []
for label,model,n,lr in (("Neo","pretrained",0,None),("Original 1000-step run","lora16",1000,read(old/"training/training-summary.json")["lr_at_save"])):
    metrics = check_report(old/f"selection/{model}-validation.json",old_lock["candidate_sha256"][model])
    rows.append(report_row(label,n,lr,metrics))
save_table(rows)

for n in range(500,5001,500):
    tag = f"step-{n:04d}"
    snapshot = train/"milestones"/tag
    metadata = read(snapshot/"ready.json")
    assert metadata["step"]==n and run_local.sha(snapshot/"adapted.pt")==metadata["merged_checkpoint_sha256"]
    native = snapshot/"optimizer.pt"
    assert run_local.sha(native)==metadata["native_checkpoint_sha256"]
    checkpoint = torch.load(native,map_location="cpu",weights_only=True)
    opt = checkpoint["optimizer"]["state"]
    assert len(opt)==summary["optimizer_state_entries"] and all(torch.isfinite(x).all() for state in opt.values() for x in state.values() if isinstance(x,torch.Tensor))
    assert checkpoint["model"]["_extra_state"]["train_infos"]["step"] + 1 == n
    del checkpoint, opt

    root = work/"validation"/tag
    root.mkdir(parents=True,exist_ok=True)
    run = run_local.Run(argparse.Namespace(work=root,device="cuda",gpu="0",threads=8,freeze_minutes=75))
    run.env.update(PYTHONPATH=str(package), TORCHINDUCTOR_CACHE_DIR=str(cache/"inductor"),TRITON_CACHE_DIR=str(cache/"triton"))
    run.stage()
    if not run.train_dir.exists():
        run.train_dir.symlink_to(snapshot,target_is_directory=True)
    assert run.train_dir.resolve()==snapshot
    frozen = run.select_dir/"lora16.pt2"
    proof = run.select_dir/"lora16-freeze.sha256"
    accept = run.select_dir/"lora16-acceptance.json"
    report = run.select_dir/"lora16-validation.json"
    if not frozen.exists():
        run.evaluate_model("reference","lora16",eager=True)
        pending = run.select_dir/"lora16.pending.pt2"
        run.call([str(work/"freeze_5000.py"),str(cache/"rtx3060-triton-tiles.json"),"--pt","freeze",
                  "-c",str(snapshot/"adapted.pt"),"-o",str(pending)],
                 timeout=run.timeout,log=run.select_dir/"lora16-freeze.log")
        proof.write_text(f"{run_local.sha(snapshot/'adapted.pt')}  {snapshot/'adapted.pt'}\n{run_local.sha(pending)}  {frozen}\n",encoding="ascii")
        pending.replace(frozen)
    run_local.manifest_check(root,proof)
    if not accept.exists():
        run.evaluate_model("accept","lora16")
    accepted = read(accept)
    digest = run_local.sha(frozen)
    assert accepted["passed"] and accepted["freeze_triton_level"]==2 and accepted["model_sha256"]==digest
    assert accepted["source_sha256"]==metadata["merged_checkpoint_sha256"] and len(accepted["rows"])==9
    assert all(0<=row["errors"][k]<=v for row in accepted["rows"] for k,v in accepted["limits"].items())
    if not report.exists():
        run.evaluate_model("score","lora16","validation")
    row = report_row("5000-step run",n,metadata["learning_rate"],check_report(report,digest))
    for f in (frozen, proof, accept, report, report.with_suffix(".jsonl"),
              run.select_dir/"lora16-reference.json",run.select_dir/"lora16-freeze.log",snapshot/"ready.json",native,snapshot/"adapted.pt"):
        copy_verified(f,f.relative_to(work))
    rows.append(row)
    save_table(rows)
    print(json.dumps(row),flush=True)

assert len(rows)==12
best = min(rows[2:],key=lambda row:row["force_rmse_eV_A"])
selection = dict(criterion="RMSE force components, 58 validation frames / 13 equally weighted groups",
                 best_checkpoint=best, final=rows[-1], same_step=rows[3], previous_run=rows[1],
                 winner_vs_pretrained=min((best, rows[0]),key=lambda row:row["force_rmse_eV_A"]),
                 validation_sha256=validation_sha)
eval_neo.put(mirror/"validation-selection.json",selection)
copy_verified(cache/"rtx3060-triton-tiles.json",Path("rtx3060-triton-tiles.json"))
manifest = mirror/"SHA256SUMS"
manifest.write_text("".join(f"{run_local.sha(f)}  {f.relative_to(mirror).as_posix()}\n"
    for f in sorted(mirror.rglob("*")) if f.is_file() and f!=manifest),encoding="ascii")
run_local.manifest_check(mirror,manifest)
run_local.Run.mark(work/"validation.complete")
print(json.dumps(selection),flush=True)

