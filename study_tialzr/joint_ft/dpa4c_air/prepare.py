"""Keep the published DPA4C model and construct the common train/validation systems."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from prepare_joint import systems


def check_published(published, embedded):
    for key, value in published.items():
        if isinstance(value, dict):
            check_published(value, embedded[key])
        elif embedded[key] != value:
            raise ValueError(f"Checkpoint disagrees with published model field {key}")


def main(data, original_config, checkpoint):
    config = json.loads(original_config.read_bytes())
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    embedded = source.get("model", source)["_extra_state"]["model_params"]
    check_published(config["model"], embedded)
    if embedded["descriptor"]["type"] != "dpa4c" or len(embedded["type_map"]) != 118:
        raise ValueError("Expected the universal DPA4C model")
    config["model"] = embedded
    config["learning_rate"].update(start_lr=3e-5, stop_lr=1e-6)
    config["optimizer"] = {"type": "Adam", "weight_decay": 0.0}
    config["training"] = {
        "numb_steps": 1000, "seed": 20261203, "save_dir": "checkpoints",
        "save_freq": 500, "max_ckpt_keep": 2, "enable_compile": False,
        "enable_ema": False, "zero_stage": 0, "change_bias_after_training": False,
        "disp_freq": 100, "disp_file": "lcurve.out", "gradient_max_norm": 5.0,
    }
    ids, counts = {}, {}
    for split, section in (("train", "training_data"), ("validation", "validation_data")):
        paths, ids[split], counts[split] = systems(data / f"{split}.extxyz", Path("deepmd") / split)
        config["training"][section] = {"systems": paths, "batch_size": 1}
        if set(counts[split]) != {"october", "december"}:
            raise ValueError(f"Missing label source in {split}")
    config["training"]["validation_data"]["numb_batch"] = 1
    if ids["train"] & ids["validation"]:
        raise ValueError("Train/validation overlap")
    Path("input.json").write_text(json.dumps(config, indent=2) + "\n")
    Path("source_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    with original_config.open("rb") as src:
        Path("published_config.sha256").write_text(hashlib.file_digest(src, "sha256").hexdigest() + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("original_config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    main(args.data, args.original_config, args.checkpoint)
