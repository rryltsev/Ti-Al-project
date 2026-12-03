"""Prepare a fresh 5000-step C-Air run from the original validated training recipe."""
import json
from pathlib import Path
import sys

from prepare_joint import systems


root = Path(sys.argv[1])
config = json.loads((root / "baseline-input.json").read_bytes())
train = config["training"]
if (train["numb_steps"], train["save_freq"], train["max_ckpt_keep"]) != (1000, 500, 2):
    raise ValueError("Unexpected parent schedule")
train.update(numb_steps=5000, max_ckpt_keep=10)
if config["learning_rate"] != dict(type="cosine", start_lr=3e-5, stop_lr=1e-6,
                                   warmup_ratio=0.003, warmup_start_factor=0.2):
    raise ValueError("Expected original cosine schedule")
counts = {}
split_ids = {}
for split, section in (("train", "training_data"), ("validation", "validation_data")):
    target = train[section]
    previous = target["systems"]
    paths, split_ids[split], counts[split] = systems(root / f"{split}.extxyz", Path("deepmd") / split)
    if [Path(p).name for p in previous] != [Path(p).name for p in paths]:
        raise ValueError("System composition or order has changed")
    target["systems"] = paths
if len(split_ids["train"]) != 149 or len(split_ids["validation"]) != 51 or split_ids["train"] & split_ids["validation"]:
    raise ValueError("Invalid train/validation split")
Path("input.json").write_text(json.dumps(config, indent=2) + "\n")
Path("source_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
