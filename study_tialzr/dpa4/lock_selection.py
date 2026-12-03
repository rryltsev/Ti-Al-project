"""Lock validation choice before any access to the held-out test labels."""
import json
from pathlib import Path
import sys

import numpy as np
from ase.io import iread


validation = {a.info["config_id"]:a for a in iread(sys.argv[1], format="extxyz")}
scores={}
for candidate in ("pretrained","finetuned"):
    source = Path("results")/(candidate+"-validation.jsonl")
    predicted = [json.loads(line) for line in source.read_text().splitlines()]
    ids = [p["config_id"] for p in predicted]
    assert len(ids)==len(validation) and set(ids)==set(validation)
    groups={}
    for p in predicted:
        a=validation[p["config_id"]]
        if set(a.symbols)=={"Ti","Al","Zr"}:
            group=str(a.info.get("split_group",a.info.get("parent_group",p["config_id"])))
            error=np.asarray(p["forces_eV_A"])-a.get_forces(apply_constraint=False)
            groups.setdefault(group,[]).append(float(np.mean(error**2)))
    assert groups, "validation has no direct ternary"
    scores[candidate]=float(np.sqrt(np.mean([np.mean(errors) for errors in groups.values()])))
Path("results/selection.json").write_text(json.dumps({
    "criterion":"Direct Ti-Al-Zr validation force component RMSE in eV/A. First equal mean of squared errors per configuration within a group, then equal mean over groups, then square root. Tie retains original model.",
    "validation_groups":list(sorted(groups)), "scores":scores, "selected":min(scores, key=scores.get),
    "candidate_sha256":{c:json.loads(Path("results",c+"-acceptance.json").read_text())["model_sha256"] for c in scores},
},indent=2)+"\n")
