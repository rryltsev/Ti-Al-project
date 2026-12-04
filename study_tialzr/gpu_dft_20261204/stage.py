"""Prepare the finite dual-A100 series on u2626. Originals stay read-only."""
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
from ase.io import read, write


RUN = Path(__file__).resolve().parent
BASE = Path("/misc/home6/u2626/sacred_anchor_dataset/dft_pipline_stage/dft_calculations_fast")
CONTROL = BASE / "sqs_mod/alpha_Ti_Al19Ti94Zr15"
GPU_EXAMPLE = BASE / "defect/alpha_Ti_prototype_vacancy_single_14"
VASP = Path("/misc/home4/u2626/SOFT/vasp.6.6.1_gpu_grace/bin/vasp_std")
FILES = ("POSCAR", "POTCAR", "INCAR", "KPOINTS")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp, path)


def paw_blocks(raw):
    blocks = re.findall(rb".*?End of Dataset[^\n]*\n", raw, re.S)
    if b"".join(blocks) != raw:
        raise ValueError("Incomplete POTCAR")
    result = {}
    for block in blocks:
        variant = re.search(rb"TITEL\s*=\s*PAW_PBE\s+(\S+)", block).group(1).decode()
        name = {"Al": "Al", "Ti_pv": "Ti", "Zr_sv": "Zr"}[variant]
        result[name] = block
    return result


def liquid(row, output):
    atoms = read(BASE / row["parent_source"] / "POSCAR")
    # Fixed parent density and coordinates. New identities give off-equilibrium
    # local environments. These are not thermodynamic liquid reference states.
    symbols = np.array(atoms.get_chemical_symbols())
    rng = np.random.default_rng(row["seed"])
    surplus, deficit = [], []
    for el, target in row["requested_counts"].items():
        sites = rng.permutation(np.flatnonzero(symbols == el))
        if len(sites) > target:
            surplus.extend(sites[target:])
        else:
            deficit.extend([el] * (target - len(sites)))
    if len(surplus) != len(deficit):
        raise ValueError("Liquid composition mismatch")
    symbols[rng.permutation(surplus)] = deficit
    atoms.set_chemical_symbols(symbols)
    write(output, atoms, format="vasp", sort=True, direct=True, vasp5=True)


def collect_rows():
    rows = [{"id": "cpu_gpu_control", "reference": str(CONTROL), "mode": "spe",
             "group": "alpha_Ti|Ti94Al19Zr15", "split": "control", "source": "",
             "purpose": "CPU/GPU numerical qualification on accepted static cell"}]
    generated = json.loads((RUN / "generated.json").read_text())
    with (RUN / "legacy_selection.csv").open(encoding="utf-8-sig") as stream:
        legacy = [dict(id="cpu_" + item["directory"].split("/")[-1], source=item["directory"],
                       mode="spe", group=item["split_group"], split=item["split"],
                       purpose=item["purpose"], cohort=item["cohort"])
                  for item in csv.DictReader(stream) if item["cohort"] != "reserve"]
    novel_liquids = []
    for tag, source, group, counts, seed in [
        ("55_25_20", "liquid/Ti7Al2Zr_equilibrium_3725", "Ti7Al2Zr|2783|1948", [110,50,40], 261204),
        ("40_20_40", "liquid/TiAlZr_equilibrium_1051", "TiAlZr|2565|1795", [80,40,80], 261205),
    ]:
        novel_liquids.append(dict(id="liquid_redecorated_" + tag, source="", parent_source=source,
                                  group=group, split="train", seed=seed, mode="spe",
                                  requested_counts=dict(zip(["Ti", "Al", "Zr"], counts)),
                                  purpose="Liquid-derived chemical environments at fixed parent density"))
    # Early coverage spans compositions, phases, thermal coordinates and stresses.
    # Slurm continues processing the other CPU cases while the A100 handles these.
    priority_sources = [10, 7, 12, 0, 13, 14, 15, 1, 11]
    # legacy is the 7 queued candidates followed by 10 previously new candidates.
    priority = [legacy[i] for i in priority_sources]
    remain = [r for r in legacy if r not in priority]
    train = [r for r in generated if r["split"] == "train"]
    other = [r for r in generated if r["split"] != "train"]
    rows += priority[:2] + novel_liquids[:1] + train[:1] + priority[2:5] + train[1:3]
    rows += novel_liquids[1:] + priority[5:] + train[3:] + remain + other
    return rows


def lineage(rows):
    with (RUN/"frozen_v2.csv").open(encoding="utf-8-sig") as stream:
        old = {r["source_directory"]: r for r in csv.DictReader(stream) if r["split"]}
    for row in rows:
        if row["split"] == "control":
            continue
        previous = old.get(row["source"] or row.get("parent_source"))
        if previous:
            if (row["group"],row["split"]) != (previous["split_group"],previous["split"]):
                raise ValueError("Frozen group assignment mismatch for " + row["id"])
            row["parent_group"] = previous["parent_group"]
        row["domain"] = (row["source"].split("/")[0] if row["source"] else
                         "liquid_redecorated" if "parent_source" in row else "ordered" if row["split"]=="external" else "bulk_alloy")


def main():
    if os.getuid() == 0 or subprocess.check_output(["id", "-un"]).strip() != b"u2626":
        raise RuntimeError("Wrong cluster account")
    if (RUN/"manifest.json").exists() or (RUN/"submission.intent.json").exists():
        raise RuntimeError("Series already staged or submitted")
    if sha(CONTROL/"vasprun.xml") != "6a70e3e7ac2320c91ef66b6bd9256397c575a5130cb79524808e864aef5ba090":
        raise RuntimeError("CPU qualification reference changed")
    gpu_script = (GPU_EXAMPLE / "run_vasp.sh").read_text()
    evidence = (GPU_EXAMPLE / "slurm-21013258.out").read_text()
    if "Offloading initialized" not in evidence or str(VASP) not in gpu_script or not VASP.is_file():
        raise RuntimeError("GPU build/provenance mismatch")
    # Use the same environment as the observed working binary. The HCA selection
    # exports its outcome for mpirun. The block starts each calculation itself.
    env_src = gpu_script[gpu_script.index("# NVHPC 25.9"):gpu_script.index("# --- Graceful VASP stop handler")]
    (RUN/"gpu-env.sh").write_text(env_src + '\nexport VASP OMPI\n')
    rows = collect_rows()
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate case identifier")
    paw = paw_blocks((CONTROL/"POTCAR").read_bytes())
    if set(paw) != {"Al", "Ti", "Zr"}:
        raise ValueError("Missing PAW species")
    for row in rows:
        directory = RUN / "cases" / row["id"]
        directory.mkdir(parents=True, exist_ok=True)
        row.setdefault("source", "")
        row["split_group"] = row["parent_group"] = row["group"]
        src = BASE/row["source"] if row["source"] else CONTROL
        if row["source"] or "reference" in row:
            poscar = src/"POSCAR"
        elif "poscar" in row:
            poscar = RUN/row["poscar"]
        else:
            liquid(row, directory/"POSCAR")
            poscar = directory/"POSCAR"
        if poscar != directory/"POSCAR":
            shutil.copyfile(poscar, directory/"POSCAR")
        species = (directory/"POSCAR").read_text().splitlines()[5].split()
        if sorted(species) != ["Al","Ti","Zr"]:
            raise ValueError("Unexpected species in " + row["id"])
        (directory/"POTCAR").write_bytes(b"".join(paw[el] for el in species))
        atoms = read(directory/"POSCAR")
        row["counts"] = dict(collections.Counter(atoms.get_chemical_symbols()))
        row["volume_A3_atom"] = atoms.get_volume()/len(atoms)
        distances = atoms.get_all_distances(mic=True)
        np.fill_diagonal(distances, np.inf)
        row["min_distance_A"] = float(distances.min())
        if row["min_distance_A"] < 1.8 or not 11 < row["volume_A3_atom"] < 28:
            raise ValueError("Geometry outside intended range " + row["id"])
        incar = (src/"INCAR").read_text()
        if not re.search(r"(?m)^\s*NSW\s*=\s*0\b", incar):
            raise ValueError("Reference input is not SPE")
        incar, count = re.subn(r"(?m)^\s*NCORE\s*=\s*\d+", "\nNCORE = 1", incar)
        if count != 1 or not re.search(r"(?m)^\s*KPAR\s*=\s*1\b", incar):
            raise ValueError("Unexpected parallelization")
        if row["mode"] == "relax":
            incar = re.sub(r"(?m)^\s*NSW\s*=\s*0\b", "\nNSW = 60", incar)
            incar = re.sub(r"(?m)^\s*IBRION\s*=\s*-1\b", "\nIBRION = 2", incar)
            incar += "\nISIF = 3\nEDIFFG = -0.02\nPOTIM = 0.4\n"
        (directory/"INCAR").write_text(incar)
        if "poscar" in row:
            shutil.copyfile(CONTROL/"PRECALC", directory/"PRECALC")
            with (directory/"kgrid.log").open("w") as out:
                subprocess.run(["bash", str(CONTROL/"getKPoints.sh")], cwd=directory, stdout=out,
                               stderr=subprocess.STDOUT, timeout=180, check=True)
        else:
            ksrc = BASE/row["parent_source"] if "parent_source" in row else src
            shutil.copyfile(ksrc/"KPOINTS", directory/"KPOINTS")
        if (directory/"KPOINTS").stat().st_size < 30:
            raise ValueError("Missing k-grid")
        if row["source"] or "reference" in row:
            hashes = {n:sha(src/n) for n in FILES}
            if not all(sha(directory/n)==hashes[n] for n in ["POSCAR","POTCAR","KPOINTS"]):
                raise ValueError("Source input mismatch")
            save(directory/"source_hashes.json", hashes)
            status = (src/".status").read_text().strip() if (src/".status").is_file() else ""
            row["staged_cpu_status"] = status
            match = re.fullmatch(r"(?:PENDING|RUNNING) (\d+)", status)
            if match:
                row["cpu_job"] = match[1]
        row["input_sha256"] = {n:sha(directory/n) for n in FILES}
    lineage(rows)
    save(RUN/"manifest.json", {"rows":rows, "control_cpu_xml_sha256":sha(CONTROL/"vasprun.xml"),
                              "gpu_binary":str(VASP), "gpu_binary_sha256":sha(VASP),
                              "runtime_example":str(GPU_EXAMPLE), "runtime_script_sha256":sha(GPU_EXAMPLE/"run_vasp.sh"),
                              "paw_component_sha256":{n: hashlib.sha256(v).hexdigest() for n,v in paw.items()}})
    print("Prepared",len(rows),"cases",flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--finalize-lineage"]:
        if list(RUN.glob("submission*json")):
            raise RuntimeError("Already submitted")
        manifest = json.loads((RUN/"manifest.json").read_text())
        lineage(manifest["rows"])
        save(RUN/"manifest.json",manifest)
    else:
        main()
