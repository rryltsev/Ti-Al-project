"""Validate one completed VASP/A100 attempt. No numerical Python dependencies."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import xml.etree.ElementTree as ET


NUMBERS = {"Al": 13, "Ti": 22, "Zr": 40}
ITERATION = re.compile(r"^\s*-+\s*Iteration\s+(\d+)\(\s*1\)")
GPUS = re.compile(r"(?:Offloading|OpenACC runtime) initialized[. :\t\r\n]*([1-9]\d*)\s+GPU(?:s| devices?)?\s+(?:detected|recognized|available)", re.I)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def vector(text, width):
    values = [float(v) for v in text.split()]
    require(len(values) == width and all(map(math.isfinite, values)), "Invalid numeric row: " + text[:120])
    return values


def det(rows):
    a, b, c = rows
    return sum(a[i] * (b[(i+1)%3]*c[(i+2)%3] - b[(i+2)%3]*c[(i+1)%3]) for i in range(3))


def sha(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def geometry_sha(symbols, cell, positions):
    # Same fixed-point lattice and wrapped, species-sorted sites as frozen joint v2.
    scaled = [round(x * 1e7) for row in cell for x in row]
    sites = sorted((NUMBERS[s], *(round(x * 1e7) % 10000000 for x in p))
                   for s, p in zip(symbols, positions))
    for site in sites:
        scaled.extend(site)
    return hashlib.sha256(struct.pack("<" + "q" * len(scaled), *scaled)).hexdigest()


def poscar_header(path):
    lines = path.read_text().splitlines()
    require(len(lines) >= 8, "Incomplete POSCAR/CONTCAR: " + str(path))
    scale = float(lines[1].strip())
    lattice = [vector(line, 3) for line in lines[2:5]]
    require(math.isfinite(scale) and scale != 0 and det(lattice) > 0, "Invalid POSCAR/CONTCAR lattice")
    types, counts = lines[5].split(), [int(v) for v in lines[6].split()]
    require(set(types) <= set(NUMBERS) and len(types) == len(set(types)) == len(counts)
            and all(n > 0 for n in counts), "Unexpected POSCAR/CONTCAR species")
    symbols = [s for s, n in zip(types, counts) for _ in range(n)]
    start = 8 + int(lines[7].lower().startswith("s"))
    require(lines[start-1].lstrip()[:1].lower() in ("c", "k", "d"), "Invalid coordinate mode")
    coordinates = lines[start:start+len(symbols)]
    require(len(coordinates) == len(symbols), "Incomplete POSCAR/CONTCAR coordinates")
    for row in coordinates:
        vector(" ".join(row.split()[:3]), 3)
    return symbols


def restart_geometry(workdir):
    """Return an intact CONTCAR for a fresh relaxation attempt. Offers no E/F/stress labels."""
    d = Path(workdir)
    require(poscar_header(d / "POSCAR") == poscar_header(d / "CONTCAR"),
            "Inconsistent species/order in CONTCAR and input")
    return d / "CONTCAR"


def outcar_steps(path, natoms):
    steps, current = [], None
    timing = footer = ionic = False
    with path.open(errors="replace") as stream:
        for line in stream:
            if "Iteration" in line:
                match = ITERATION.match(line)
                if match:
                    require(int(match.group(1)) == len(steps) + 1, "Nonsequential OUTCAR ionic steps")
                    current = {"ediff": False}
                    steps.append(current)
            if current is None:
                continue
            if "aborting loop because EDIFF" in line:
                current["ediff"] = bool(re.search(r"EDIFF (?:is|was) reached\b", line, re.I))
            elif line.lstrip().startswith("in kB "):
                current["stress"] = vector(line.split("in kB", 1)[1], 6)
            elif "TOTAL-FORCE (eV/Angst)" in line:
                require(next(stream, "").strip().startswith("---"), "Incomplete OUTCAR force table")
                current["forces"] = [vector(next(stream, ""), 6)[3:] for _ in range(natoms)]
                require(next(stream, "").strip().startswith("---"), "Unexpected OUTCAR atom count")
            elif "TOTEN" in line and "free" in line and "=" in line:
                current["toten"] = vector(line.split("=", 1)[1].split("eV")[0], 1)[0]
            elif "reached required accuracy" in line.lower():
                ionic = True
            elif "General timing and accounting" in line:
                timing = True
            elif "Voluntary context switches" in line:
                footer = timing
    require(steps and footer, "OUTCAR missing ionic steps or normal termination")
    return steps, ionic


def xml_steps(path):
    # Eigenvalues, projections and DOS can be much larger than the full trajectory.
    # Discard their descendants during parsing, including repeated electronic spectra.
    params, symbols, frames = {}, [], []
    depth = skip = 0
    for event, elem in ET.iterparse(str(path), events=("start", "end")):
        if event == "start":
            depth += 1
            if not skip and elem.tag in ("eigenvalues", "projected", "dos", "scstep"):
                skip = depth
            continue
        if skip:
            elem.clear()
            if depth == skip:
                skip = 0
        elif elem.tag == "parameters":
            params = {a.get("name"): a.text.strip() for a in elem.iter("i") if a.text}
            elem.clear()
        elif elem.tag == "atominfo":
            symbols = [r.findtext("c", "").strip() for r in elem.findall("./array[@name='atoms']/set/rc")]
            elem.clear()
        elif elem.tag == "calculation":
            def table(key):
                return [vector(r.text or "", 3) for r in elem.findall(key + "/v")]
            def value(key):
                return vector(elem.findtext("./energy/i[@name='" + key + "']", ""), 1)[0]
            f = {"cell": table("./structure/crystal/varray[@name='basis']"),
                 "positions": table("./structure/varray[@name='positions']"),
                 "forces": table("./varray[@name='forces']"), "stress": table("./varray[@name='stress']"),
                 "toten": value("e_fr_energy"), "sigma0": value("e_0_energy"),
                 "scf_steps": len(elem.findall("scstep"))}
            require(len(f["cell"]) == len(f["stress"]) == 3 and det(f["cell"]) > 0
                    and len(f["positions"]) == len(f["forces"]) == len(symbols) > 0 and f["scf_steps"] > 0,
                    "Incomplete XML cell, force, stress, or SCF data")
            frames.append(f)
            elem.clear()
        depth -= 1
    return params, symbols, frames


def read_attempt(workdir, mode, gpu_run=True):
    d = Path(workdir)
    mode = mode.lower()
    require(mode in ("spe", "relax"), "Mode must be spe or relax")
    gpu = None
    if gpu_run:
        with (d / "vasp.log").open(errors="replace") as stream:
            gpu = GPUS.search("".join(stream.readline() for _ in range(180)))
        require(gpu is not None and int(gpu.group(1)) == 2, "Expected two GPUs in VASP log")
    symbols = poscar_header(d / "POSCAR")
    steps, ionic = outcar_steps(d / "OUTCAR", len(symbols))
    params, xml_symbols, frames = xml_steps(d / "vasprun.xml")
    if gpu_run:
        require(int(params["IALGO"]) == 38, "Effective electronic algorithm differs from ALGO=Normal")
    require(symbols == xml_symbols and len(steps) == len(frames), "OUTCAR/XML/POSCAR structure mismatch")
    nsw, ibrion = int(params["NSW"]), int(params["IBRION"])
    if mode == "spe":
        require(nsw == 0 and len(frames) == 1, "Expected a single static calculation")
    else:
        require(nsw > 0 and ibrion in (1, 2, 3) and int(params["ISIF"]) == 3, "Expected ISIF=3 relaxation")
        require(ionic, "Relaxation did not reach required ionic accuracy")
    ediff = float(params["EDIFF"])
    require(math.isfinite(ediff) and ediff > 0, "Invalid EDIFF")
    stress_indices = [(0,0), (1,1), (2,2), (0,1), (1,2), (2,0)]
    for i, (step, frame) in enumerate(zip(steps, frames), 1):
        require(step["ediff"] and frame["scf_steps"] <= int(params["NELM"]), "SCF not converged at step %d" % i)
        require(all(k in step for k in ("toten", "forces", "stress")), "Missing OUTCAR labels at step %d" % i)
        df = max(abs(a-b) for x, y in zip(frame["forces"], step["forces"]) for a,b in zip(x,y))
        ds = max(abs(frame["stress"][i1][i2]-s) for (a,b),s in zip(stress_indices,step["stress"])
                 for i1,i2 in ((a,b),(b,a)))
        require(abs(frame["toten"]-step["toten"]) <= 2e-5 and df <= 2e-5 and ds <= 1e-3,
                "OUTCAR/XML E/F/stress disagreement at step %d" % i)
        frame["geometry_sha256"] = geometry_sha(symbols, frame["cell"], frame["positions"])
    last = frames[-1]
    summary = dict(mode=mode, steps=len(frames), electronic_converged=True,
                   ionic_converged=ionic if mode == "relax" else None, ediff_eV=ediff,
                   gpu_banner=gpu.group(0).strip() if gpu else None, composition=dict(Counter(symbols)),
                   toten_eV=last["toten"], E_sigma0_eV=last["sigma0"],
                   last_geometry_sha256=last["geometry_sha256"], vasp_xml_sha256=sha(d / "vasprun.xml"),
                   max_force_eV_A=max(math.sqrt(sum(v*v for v in f)) for f in last["forces"]),
                   final_stress_kbar=last["stress"])
    return summary, symbols, frames


def validate(workdir, mode):
    return read_attempt(workdir, mode)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "export"])
    parser.add_argument("input")
    parser.add_argument("target", help="spe/relax for validate, fresh output directory for export")
    parser.add_argument("--frozen", type=Path, help="frozen joint v2 CSV, default beside results.jsonl")
    args = parser.parse_args()
    try:
        if args.action == "export":
            from export_labels import export
            result = export(Path(args.input), Path(args.target), args.frozen)
        else:
            result = validate(Path(args.input), args.target)
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (ValueError, OSError, KeyError, IndexError, ET.ParseError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        sys.exit(1)
