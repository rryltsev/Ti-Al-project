"""Lock the force-RMSE minimum across the initial model and the ten saved checkpoints."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(root, out):
    accept0 = json.loads((root/"archives/pretrained-acceptance.json").read_bytes())
    endpoint = json.loads((root/"archives/parent-selection.json").read_bytes())
    steps = range(0, 5001, 500)
    cmd = [sys.executable, str(root/"score_holdout.py"), str(root/"validation.extxyz"), str(out/"metrics")]
    hashes = {}
    for step in steps:
        predicted = root/"archives/pretrained-validation.jsonl" if step == 0 else out/f"step-{step}/validation.jsonl"
        cmd += ["--prediction", f"step{step}", str(predicted)]
        if step:
            folder = out/f"step-{step}"
            a = json.loads((folder/"acceptance.json").read_bytes())
            if not (a["passed"] and a["model_sha256"] == digest(folder/"model.pt2") and 
                    a["source_sha256"] == digest(folder/"native.pt") and a["freeze_triton_level"] == 2 and
                    all(a[k] == accept0[k] for k in ("limits","versions","flags","train_sha256")) and
                    [p["config_id"] for p in a["probes"]] == [p["config_id"] for p in accept0["probes"]]):
                raise ValueError(f"Failed scientific acceptance for step {step}")
        else:
            a = accept0
        hashes[step] = {"model_sha256": a["model_sha256"], "validation_predictions_sha256": digest(predicted)}
    subprocess.run(cmd, check=True)
    with (out/"metrics/metrics.csv").open(encoding="utf8") as f:
        rows = [row for row in csv.DictReader(f) if row["dimension"] == "all"]
    if len(rows) != len(steps) or any((r["frames"],r["groups"]) != ("51","11") for r in rows):
        raise ValueError("Full validation required for every saved model")
    with (out/"metrics/frames.csv").open(encoding="utf8") as f:
        groups = {r["group"] for r in csv.DictReader(f)}
    if sorted(groups) != endpoint["validation_groups"]:
        raise ValueError("Validation groups differ from original evaluation")
    scores = {int(r["model"][4:]): float(r["F_group_RMSE_eV_A"]) for r in rows}
    if set(scores) != set(steps) or abs(scores[0] - endpoint["scores"]["pretrained"]) > 1e-12:
        raise ValueError("Missing candidate or altered baseline")
    selected = min(steps, key=lambda s: (scores[s],s))
    (out/"selection.json").write_text(json.dumps(dict(selected_step=selected, scores=scores,
          rule="Minimum full validation group-balanced force-component RMSE in eV/A; ties take the earlier step.",
          validation_groups=sorted(groups), references_sha256=digest(root/"validation.extxyz"),
          candidate_hashes=hashes), indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
