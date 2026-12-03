"""Build training and validation systems. October contributes only verified force labels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from ase.io import iread
import numpy as np


ELEMENTS = ("Ti", "Al", "Zr")


def systems(source, target):
    groups = defaultdict(list)
    ids = set()
    roles = Counter()
    for atoms in iread(source, format="extxyz"):
        cid = atoms.info["config_id"]
        symbols = atoms.get_chemical_symbols()
        if set(symbols) != set(ELEMENTS) or not atoms.pbc.all() or cid in ids:
            raise ValueError(f"Unexpected elements, periodicity, or duplicate ID at {cid}")
        ids.add(cid)
        protocol = atoms.info["source_protocol"]
        if protocol not in ("october", "december"):
            raise ValueError(protocol)
        efs = protocol == "december"
        if bool(int(atoms.info["use_energy"])) != efs or bool(int(atoms.info["use_virial"])) != efs:
            raise ValueError(f"Unrecognized label mask for {cid}")
        types = np.asarray([ELEMENTS.index(s) for s in symbols])
        idx = np.argsort(types, kind="stable")
        fields = {"coord": atoms.positions[idx].ravel(),
                  "box": atoms.cell.array.ravel(),
                  "force": atoms.get_forces(apply_constraint=False)[idx].ravel()}
        if efs:
            fields.update(energy=atoms.get_potential_energy(),
                          virial=-atoms.get_volume() * atoms.get_stress(voigt=False, apply_constraint=False).ravel())
        if not all(np.all(np.isfinite(x)) for x in fields.values()):
            raise ValueError(f"Nonfinite label or geometry at {cid}")
        groups[protocol, tuple(types[idx])].append((cid, fields))
        roles[protocol] += 1
    result = []
    for (protocol, types), frames in sorted(groups.items()):
        folder = target / (protocol + "_" + "-".join(s+str(types.count(i)) for i,s in enumerate(ELEMENTS)))
        dataset = folder / "set.000"
        dataset.mkdir(parents=True)
        (folder/"type_map.raw").write_text("\n".join(ELEMENTS)+"\n")
        (folder/"type.raw").write_text("\n".join(map(str,types))+"\n")
        (folder/"ids.json").write_text(json.dumps([cid for cid,_ in frames]))
        for key in frames[0][1]:
            np.save(dataset/(key+".npy"), np.array([fields[key] for _,fields in frames], dtype=np.float64))
        result.append(str(folder.resolve()))
    return result, ids, roles


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("original_config",type=Path)
    p.add_argument("original_checkpoint",type=Path)
    args = p.parse_args()
    config = json.loads(Path(__file__).with_name("neo_input.json").read_text())
    import torch
    wrapped = torch.load(args.original_checkpoint, map_location="cpu", weights_only=True)
    state = wrapped.get("model",wrapped)
    config["model"] = state["_extra_state"]["model_params"]
    published = json.loads(args.original_config.read_text())["model"]
    if config["model"]["type_map"] != published["type_map"]:
        raise ValueError("Air checkpoint element order differs from published configuration")
    config["model"]["use_compile"] = False
    config["learning_rate"]["start_lr"] = 3e-5
    config["training"].update(numb_steps=1000, seed=20261203, save_freq=500, max_ckpt_keep=2)
    split_ids = {}
    counts = {}
    for split, section in [("train", "training_data"), ("validation", "validation_data")]:
        files, split_ids[split], counts[split] = systems(args.data/(split+".extxyz"),Path("deepmd")/split)
        config["training"][section]["systems"] = files
    if split_ids["train"] & split_ids["validation"] or not counts["train"]["december"]:
        raise ValueError("Overlap or missing December train anchors")
    Path("input.json").write_text(json.dumps(config,indent=2)+"\n")
    Path("source_counts.json").write_text(json.dumps(counts,indent=2)+"\n")
