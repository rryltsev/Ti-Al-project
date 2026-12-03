"""Convert labelled ASE configs to composition-homogeneous DeepMD systems."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from ase.io import iread

ELEMENTS = ["Ti", "Al", "Zr"]


def write_split(source, output):
    directory_ids = set()
    groups = defaultdict(list)
    for atoms in iread(source, format="extxyz"):
        identity = str(atoms.info["config_id"])
        if identity in directory_ids:
            raise ValueError(f"Repeated config_id {identity} in {source}")
        directory_ids.add(identity)
        if not all(atoms.pbc) or not set(atoms.get_chemical_symbols()) <= set(ELEMENTS):
            raise ValueError(f"Unsupported cell or elements for {identity}")
        symbols = np.array(atoms.get_chemical_symbols())
        ordering = np.argsort([ELEMENTS.index(s) for s in symbols], kind="stable")
        types = tuple(np.array([ELEMENTS.index(s) for s in symbols])[ordering].tolist())
        fields = {
            "coord": atoms.positions[ordering].flatten(),
            "box": atoms.cell.array.flatten(),
            "energy": atoms.get_potential_energy(),
            "force": atoms.get_forces(apply_constraint=False)[ordering].flatten(),
            "virial": -atoms.get_volume() * atoms.get_stress(voigt=False, apply_constraint=False).flatten(),
        }
        if not all(np.isfinite(v).all() for v in fields.values()):
            raise ValueError(f"Nonfinite {identity}")
        groups[types].append((identity, fields))
    systems = []
    for types, group in sorted(groups.items()):
        name = "-".join(f"{s}{types.count(i)}" for i, s in enumerate(ELEMENTS))
        system = output / name
        dataset = system / "set.000"
        dataset.mkdir(parents=True, exist_ok=False)
        (system / "type_map.raw").write_text("\n".join(ELEMENTS)+"\n")
        (system / "type.raw").write_text("\n".join(map(str, types))+"\n")
        (system / "ids.json").write_text(json.dumps([row[0] for row in group], indent=2))
        for key in group[0][1]:
            np.save(dataset/(key+".npy"), np.array([row[1][key] for row in group], dtype=np.float64))
        systems.append(str(system.resolve()))
    return systems, directory_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    cfg = json.loads(Path(__file__).with_name("neo_input.json").read_text())
    ids = {}
    for split in ("train","validation"):
        systems, ids[split] = write_split(args.dataset/(split+".extxyz"), Path("deepmd")/split)
        cfg["training"][split+"_data" if split == "validation" else "training_data"]["systems"] = systems
        print(split,len(ids[split]),"configs",len(systems),"systems")
    if ids["train"] & ids["validation"]:
        raise ValueError("Overlapping train and validation IDs")
    Path("input.json").write_text(json.dumps(cfg, indent=2)+"\n")


if __name__ == "__main__":
    main()
