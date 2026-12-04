"""Build reproducible bulk inputs for the December A100 campaign with Python 3.9+."""
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
OUTPUT = STUDY.parent / "output"
REFERENCES = STUDY / "references"
ELEMENTS = ("Ti", "Al", "Zr")
IMAGES = list(itertools.product((-1, 0, 1), repeat=3))
TRIALS = 128


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def composition(counts):
    divisor = math.gcd(*counts)
    return tuple(n // divisor for n in counts)


def read_poscar(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    if float(lines[1]) != 1 or not lines[7].lower().startswith("direct"):
        raise ValueError(f"Unexpected POSCAR format in {path}")
    cell = [tuple(map(float, line.split())) for line in lines[2:5]]
    symbols = [el for el, n in zip(lines[5].split(), lines[6].split()) for _ in range(int(n))]
    xyz = [tuple(map(float, l.split()[:3])) for l in lines[8:8 + len(symbols)]]
    if len(symbols) != len(xyz):
        raise ValueError(f"Missing sites in {path}")
    return cell, xyz, symbols


def tile(cell, xyz, symbols, reps):
    big = [tuple(reps[k] * v for v in row) for k, row in enumerate(cell)]
    coords, labels = [], []
    for shift in itertools.product(*(range(n) for n in reps)):
        for point, el in zip(xyz, symbols):
            coords.append(tuple((s + p) / n for s, p, n in zip(shift, point, reps)))
            labels.append(el)
    return big, coords, labels


def volume(cell):
    a, b, c = cell
    return sum(a[k] * (b[(k+1)%3] * c[(k+2)%3] - b[(k+2)%3] * c[(k+1)%3]) for k in range(3))


def squared(cartesian_basis, fractional):
    a, b, c = cartesian_basis
    x, y, z = fractional
    return sum((x * a[k] + y * b[k] + z * c[k]) ** 2 for k in range(3))


def distances(cell, coords):
    # The chosen orthogonal, 60-degree and 120-degree bases are reduced.
    out = {}
    for i, j in itertools.combinations(range(len(coords)), 2):
        delta = [a - b for a, b in zip(coords[i], coords[j])]
        dx, dy, dz = [v - round(v) for v in delta]
        out[i, j] = math.sqrt(min(squared(cell, (dx+x, dy+y, dz+z)) for x, y, z in IMAGES))
    return out


def decorate(parent, sites, counts, pair_dist, seed):
    """Select a deterministic decoration with representative nearest-shell pair counts."""
    site_set = set(sites)
    eligible = [(i, j, d) for (i, j), d in pair_dist.items() if i in site_set and j in site_set]
    cutoff = min(d for i, j, d in eligible) * 1.10
    bonds = [(i, j) for i, j, d in eligible if d <= cutoff]
    occupations = [el for el, n in zip(ELEMENTS, counts) for _ in range(n)]
    if len(occupations) != len(sites):
        raise ValueError("Occupation count differs from the number of mixing sites")
    total = len(sites)
    expected = {}
    for a, b in itertools.combinations_with_replacement(sorted(set(occupations)), 2):
        na, nb = occupations.count(a), occupations.count(b)
        prob = (na * (na - 1) if a == b else 2 * na * nb) / (total * (total - 1))
        expected[a, b] = len(bonds) * prob
    best_score = math.inf
    for trial in range(TRIALS):
        ordered = sorted(sites, key=lambda i: hashlib.sha256(f"{seed}|{trial}|{i}".encode()).digest())
        symbols = list(parent)
        for i, el in zip(ordered, occupations):
            symbols[i] = el
        got = Counter(tuple(sorted((symbols[i], symbols[j]))) for i, j in bonds)
        score = sum((got[p] - target) ** 2 for p, target in expected.items())
        if score < best_score:
            best_score, best, selected = score, symbols, trial
    return best, {"seed": seed, "trials": TRIALS, "trial_selected": selected,
                  "mixing_sites": len(sites), "shell_cutoff_A": round(cutoff, 6),
                  "shell_bonds": len(bonds), "rms_pair_fraction_residual":
                  round(math.sqrt(best_score / len(expected)) / len(bonds), 6)}


def emit(case, cell, xyz, symbols, target, pairs):
    name = case["id"]
    counts = tuple(symbols.count(el) for el in ELEMENTS)
    if counts != target or any(n <= 0 for n in target) or len(xyz) != sum(counts):
        raise ValueError(f"{name}: inconsistent stoichiometry")
    rho = volume(cell) / sum(counts)
    self_image = min(math.sqrt(squared(cell, v)) for v in IMAGES if any(v))
    closest = min(self_image, min(pairs.values()))
    if not (2.25 < closest < 3.6 and 14 < rho < 24):
        raise ValueError(f"{name}: unexpected minimum distance or volume {closest}, {rho}")
    poscar = HERE / "inputs" / name / "POSCAR"
    poscar.parent.mkdir(parents=True, exist_ok=True)
    lines = [name, "1.0", *(" ".join(f"{x:.12f}" for x in row) for row in cell),
             " ".join(ELEMENTS), " ".join(map(str, counts)), "Direct"]
    for el in ELEMENTS:
        lines.extend(" ".join(f"{v:.12f}" for v in p) for p, s in zip(xyz, symbols) if s == el)
    poscar.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    case.update(poscar=poscar.relative_to(HERE).as_posix(), mode="relax", counts=dict(zip(ELEMENTS, counts)),
                natoms=sum(counts), min_distance_A=round(closest, 6), volume_A3_atom=round(rho, 6),
                sha256=sha(poscar))
    return case


def known_compositions():
    coverage = OUTPUT / "Ti-Al-Zr_composition_domain_20261203.csv"
    priority = OUTPUT / "Ti-Al-Zr_DFT_priority_20261203.csv"
    with coverage.open(encoding="utf-8-sig") as stream:
        known = {composition(tuple(map(int, r["Ti:Al:Zr"].split(":")))) for r in csv.DictReader(stream)}
    with priority.open(encoding="utf-8-sig") as stream:
        known.update(composition(tuple(int(row[e]) for e in ELEMENTS)) for row in csv.DictReader(stream))
    bench = REFERENCES / "benchmark.json"
    known.update(composition(tuple(p["composition"].get(el, 0) for el in ELEMENTS))
                 for p in json.loads(bench.read_text(encoding="utf-8"))["phases"])
    gamma = STUDY / "gamma_lattice" / "spec.json"
    known.update(composition(tuple(p["counts"][el] for el in ELEMENTS))
                 for p in json.loads(gamma.read_text(encoding="utf-8"))["experiments"])
    files = [coverage, priority, bench, gamma]
    return known, {p.relative_to(STUDY.parent).as_posix(): sha(p) for p in files}


def main():
    known, sources = known_compositions()
    cases = []
    split_by_composition = {}
    basis = REFERENCES / "structures"
    alpha2 = basis / "mp-1823.vasp"
    gamma = basis / "mp-1953.vasp"
    hcp = basis / "mp-46.vasp"
    split_note = ("v3 new composition group. Preserve v2 member assignments. Training on new gamma/beta "
                  "compositions changes the interpretation of v2 phase-level holdouts.")

    def add(phase, template, reps, target, split, group, purpose, source, seed, mix_ti_only, vpa=None):
        formula = "".join(f"{el}{n}" for el, n in zip(ELEMENTS, target))
        label = f"{phase}_{formula}"
        reduced = composition(target)
        if reduced in known or split_by_composition.setdefault(reduced, (split, group)) != (split, group):
            raise ValueError(f"Historical or cross-split composition overlap in {label}")
        cell, xyz, parent = tile(*template, reps)
        if vpa is not None:
            factor = (vpa * len(parent) / volume(cell)) ** (1 / 3)
            cell = [tuple(x * factor for x in row) for row in cell]
        pairs = distances(cell, xyz)
        sites = [i for i, el in enumerate(parent) if el == "Ti"] if mix_ti_only else list(range(len(parent)))
        mix_counts = (target[0], 0, target[2]) if mix_ti_only else target
        symbols, metrics = decorate(parent, sites, mix_counts, pairs, seed)
        provenance = {"template": source, "replication": reps, "initial_volume_target_A3_atom": vpa,
                      "occupations": ("Ti/Zr mixing on Ti sublattice. Al sublattice fully occupied by Al."
                                      if mix_ti_only else "Substitutional Ti/Al/Zr on all sites."),
                      "decoration": "First-shell pair-count fit to fixed-composition random occupations.",
                      "decoration_check": metrics, "split_policy": split_note,
                      "composition_screen_sources_sha256": sources}
        row = dict(id=label, group=group, split=split, purpose=purpose, provenance=provenance)
        cases.append(emit(row, cell, xyz, symbols, target, pairs))

    def origin(path):
        return {"file": path.relative_to(STUDY).as_posix(), "sha256": sha(path)}

    for zr, split in [(3, "train"), (9, "train"), (6, "validation")]:
        target = (32-zr, 32, zr)
        add("gamma_L10", read_poscar(gamma), (4, 4, 2), target, split, f"gamma_L10_Zr{zr}_of64",
            "Equilibrium lattice and energy of gamma-TiAl along the 50 at.% Al section.",
            origin(gamma), 1100 + zr, True, 16.22 + 5.0 * zr / 64)
    for zr in (5, 10):
        target = (48-zr, 16, zr)
        add("alpha2_D019", read_poscar(alpha2), (2, 2, 2), target, "train", f"alpha2_D019_Zr{zr}_of64",
            "Equilibrium volume and mixing energy of Zr-bearing ordered Ti3Al.",
            origin(alpha2), 1900 + zr, True, 16.68 + 5.0 * zr / 64)

    # Alpha and beta receive the same initial volume and composition, with independent decorations.
    bcc = ([(1,0,0), (0,1,0), (0,0,1)], [(0,0,0), (0.5,0.5,0.5)], ["Ti", "Ti"])
    for target, split in [((30,8,16), "train"), ((40,8,6), "test")]:
        group = "alpha_beta_" + "_".join(map(str, target))
        # Approximate elemental volumes set only the starting cell.
        vpa = sum(n * v for n, v in zip(target, (17.37, 16.47, 23.53))) / sum(target)
        for phase, parent, src, seed in [("alpha_hcp", read_poscar(hcp), origin(hcp), 19400),
                                        ("beta_bcc", bcc, {"prototype": "conventional bcc, two sites"}, 22900)]:
            add(phase, parent, (3,3,3), target, split, group,
                "Matched hcp/bcc energy and equilibrium volume at fixed composition; inspect relaxed topology.",
                src, seed + target[2], False, vpa)

    for mpid, target in [("mp-1215242", (4,2,2)), ("mp-1064892", (1,1,2))]:
        path = basis / f"{mpid}.vasp"
        cell, xyz, symbols = read_poscar(path)
        case = dict(id=f"ordered_{mpid}", split="external", group=f"external_{mpid}",
                    purpose="Ordered ternary reference under the project DFT protocol; external-only benchmark.",
                    provenance={"template": origin(path), "occupations": "Published ordered cell.",
                                "split_policy": "External for all steps; same source as the public benchmark."})
        cases.append(emit(case, cell, xyz, symbols, target, distances(cell, xyz)))
    if len(cases) != len(set(c["id"] for c in cases)):
        raise ValueError("Duplicate structure identifiers")
    (HERE / "generated.json").write_bytes((json.dumps(cases, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
