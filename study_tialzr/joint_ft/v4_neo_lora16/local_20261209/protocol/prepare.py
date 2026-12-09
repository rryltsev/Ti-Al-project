"""Prepare only the frozen v4 training and validation splits for native DeepMD."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from ase.io import iread


ELEMENTS = ("Ti", "Al", "Zr")
SPLITS = {
    "train": ("aec992b57990e5d1ee934692904cf1b1e1599041daea305701efea638868d089", 74, 116),
    "validation": ("8cb3ce85f43014e3adb0d912c92306a2203cc4864c4b393bf657bc51401d5842", 26, 32),
}
BASE_SHA256 = "fd7f34ae28f921201e4a0328ddf56179892752084f8363e7796038201471c989"
SEED = 20261207


def checksum(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def convert(source, destination, split):
    expected_hash, full_count, force_count = SPLITS[split]
    if checksum(source) != expected_hash:
        raise ValueError(f"Unexpected v4 split checksum for {source}")
    groups = defaultdict(list)
    identifiers = set()
    split_groups = set()
    counts = Counter()
    for atoms in iread(source, format="extxyz"):
        info = atoms.info
        identity = info["config_id"]
        species = atoms.get_chemical_symbols()
        if identity in identifiers or set(species) != set(ELEMENTS) or not atoms.pbc.all():
            raise ValueError(f"Unexpected structure {identity}")
        identifiers.add(identity)
        split_groups.add(info["split_group"])
        protocol = info["source_protocol"]
        full = protocol == "december"
        if protocol not in ("december", "october") or any(
            int(info[k]) != int(full) for k in ("use_energy", "use_virial")
        ):
            raise ValueError(f"Unexpected label mask at {identity}")
        types = np.array([ELEMENTS.index(s) for s in species])
        order = np.argsort(types, kind="stable")
        fields = {
            "coord": atoms.positions[order].ravel(),
            "box": atoms.cell.array.ravel(),
            "force": atoms.get_forces(apply_constraint=False)[order].ravel(),
        }
        if full:
            fields["energy"] = atoms.get_potential_energy()
            fields["virial"] = -atoms.get_volume() * atoms.get_stress(
                voigt=False, apply_constraint=False
            ).ravel()
        if not all(np.isfinite(x).all() for x in fields.values()):
            raise ValueError(f"Nonfinite data for {identity}")
        groups[protocol, tuple(types[order])].append((identity, fields))
        counts[protocol] += 1
    if counts != {"december": full_count, "october": force_count}:
        raise ValueError(f"Unexpected counts for {split}: {counts}")
    systems = []
    for (protocol, types), frames in sorted(groups.items()):
        name = "-".join(f"{s}{types.count(i)}" for i, s in enumerate(ELEMENTS))
        system = destination / f"{protocol}_{name}"
        data = system / "set.000"
        data.mkdir(parents=True)
        (system / "type_map.raw").write_text("\n".join(ELEMENTS) + "\n")
        (system / "type.raw").write_text("\n".join(map(str, types)) + "\n")
        write_json(system / "ids.json", [identity for identity, _ in frames])
        for name in frames[0][1]:
            np.save(data / (name + ".npy"), np.asarray([f[name] for _, f in frames], dtype=np.float64))
        systems.append(str(system.resolve()))
    return systems, identifiers, split_groups, dict(counts)


def prepare(data_root, source):
    import torch

    if checksum(source) != BASE_SHA256:
        raise ValueError("Unexpected DPA4-Neo-OMat24 source model")
    wrapped = torch.load(source, map_location="cpu", weights_only=True)
    state = wrapped.get("model", wrapped)
    model = state["_extra_state"]["model_params"].copy()
    model.update(lora={"rank": 16, "alpha": 16}, use_compile=False)
    if not set(ELEMENTS).issubset(model["type_map"]):
        raise ValueError("Pretrained model does not cover the requested species")
    # Native --init-model with a bare model state retains the pretrained energy
    # origin and creates a fresh optimizer before injecting the LoRA modules.
    torch.save(state, "initialization.pt")
    systems = {}
    rows = {}
    groups = {}
    counts = {}
    for split in SPLITS:
        systems[split], rows[split], groups[split], counts[split] = convert(
            data_root / f"{split}.extxyz", Path("deepmd") / split, split
        )
    if rows["train"] & rows["validation"] or groups["train"] & groups["validation"]:
        raise ValueError("Training and validation overlap")
    training = {
        "training_data": {"systems": systems["train"], "batch_size": 1},
        "validation_data": {"systems": systems["validation"], "batch_size": 1, "numb_batch": 8},
        "stat_file": "statistics.hdf5", "stat_file_mode": "update", "gradient_max_norm": 5,
        "save_freq": 100, "save_dir": "checkpoints", "max_ckpt_keep": 2, "enable_ema": False,
        "disp_file": "lcurve.out", "disp_freq": 100, "disp_avg": True, "disp_training": True,
        "time_training": True, "zero_stage": 0, "seed": SEED, "numb_steps": 1000,
    }
    config = {
        "model": model,
        "learning_rate": {"type": "cosine", "start_lr": 3e-5, "stop_lr": 1e-6,
                          "warmup_ratio": 0.003, "warmup_start_factor": 0.2},
        "loss": {"type": "ener", "loss_func": "mae", "f_use_norm": True,
                 "start_pref_e": 20, "limit_pref_e": 20, "start_pref_f": 20,
                 "limit_pref_f": 20, "start_pref_v": 5, "limit_pref_v": 5},
        "optimizer": {"type": "HybridMuon", "muon_mode": "slice", "enable_gram": False,
                      "magma_muon": False, "lr_adjust": 0., "weight_decay": 0.01},
        "training": training,
        "validating": {"compiled_infer": False, "tf32_infer": False, "amp_infer": False,
                       "save_best_dir": "checkpoints_best"},
    }
    write_json("input.json", config)
    write_json("source_counts.json", {"frames": counts, "split_sha256": {s: SPLITS[s][0] for s in SPLITS},
                                     "base_sha256": BASE_SHA256})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    prepare(args.data, args.source)
