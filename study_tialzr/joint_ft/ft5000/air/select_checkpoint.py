"""Choose the lowest group-balanced validation RMSE before any test prediction."""
import csv
import hashlib
import json
import os
from pathlib import Path

from score_holdout import measure, references, summarize

root = Path(os.environ["SLURM_SUBMIT_DIR"])
validation = root / "data/validation.extxyz"
refs = references(validation)
rows = []
for step in range(0, 5001, 500):
    folder = Path("results") / str(step)
    pred = folder / "validation.jsonl" if step else root / "pretrained-validation.jsonl"
    proof = folder / "acceptance.json" if step else root / "pretrained-acceptance.json"
    model = folder / "adapted.pt2" if step else Path(os.environ["BASELINE_PT2"])
    accepted = json.loads(proof.read_bytes())
    with model.open("rb") as f:
        model_hash = hashlib.file_digest(f, "sha256").hexdigest()
    if not accepted["passed"] or accepted["model_sha256"] != model_hash:
        raise ValueError(f"Export acceptance mismatch at step {step}")
    predictions = [json.loads(line) for line in pred.read_bytes().splitlines()]
    if len(predictions) != len(refs) or {p["config_id"] for p in predictions} != refs.keys():
        raise ValueError(f"Incomplete validation at step {step}")
    score = summarize([measure(refs[p["config_id"]], p) for p in predictions])
    if (score["frames"], score["groups"]) != (51, 11):
        raise ValueError("Incorrect validation panel")
    rows.append(dict(step=step, **score, model_sha256=model_hash,
                     prediction_sha256=hashlib.sha256(pred.read_bytes()).hexdigest()))
best = min(rows, key=lambda r: r["F_group_RMSE_eV_A"])
with Path("results/validation.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
Path("results/selection.json").write_text(json.dumps(dict(selected_step=best["step"], selected=best,
    validation_sha256=hashlib.sha256(validation.read_bytes()).hexdigest(),
    criterion="Lowest group-balanced force component RMSE. Earliest step wins a tie."), indent=2))
