"""Rebuild the Si geometry-only benchmark from audited inputs and fixed lattice recipes."""
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import shlex
import zipfile

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
AUDIT = ROOT / "audit/status_2026-12-01"
ELEMENTS = ("Ti", "Al", "Zr", "Si")
NUMBERS = {"Ti": 22, "Al": 13, "Zr": 40, "Si": 14}
LOCAL = [
    "basic/Ti0.625Si0.375", "basic/Ti0.33333333Si0.66666667",
    "basic_displacement/Ti5Si3_prototype_304", "basic_displacement/TiSi2_prototype_28",
    "basic_md/Ti5Si3_prototype_712", "basic_md/TiSi2_prototype_810",
    "defect/alpha2_Ti3Al_prototype_substitution_single_79",
    "defect/C11b_Al2Ti_sqs_interstitial_base_3761",
    "defect/C54_TiSi2_sqs_interstitial_0.04_2969",
    "defect/D022_Al3Ti_sqs_substitution_base_3653",
    "liquid/Ti14Al5Si_compressed_2631",
]
POOL = [
    "liquid/TiAlZrSi_compressed_3848", "liquid/TiAlZrSi_compressed_6161",
    "liquid/TiAlZrSi_equilibrium_1617", "liquid/TiAlZrSi_equilibrium_5458",
    "strain/Ti5Si3_prototype_volume_0.96_3571", "strain/TiSi2_prototype_shear_0.02_2675",
]


def read_index(name, key):
    with (AUDIT / name).open(encoding="utf-8-sig", newline="") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def read_xyz(stream):
    for size in stream:
        meta = dict(x.split("=", 1) for x in shlex.split(next(stream)))
        lattice = np.fromstring(meta["Lattice"], sep=" ").reshape(3, 3)
        assert meta["pbc"] == "T T T" and meta["Properties"] == "species:S:1:pos:R:3:forces:R:3"
        atoms = [next(stream).split() for _ in range(int(size))]
        yield (meta, lattice, [row[0] for row in atoms],
               np.array([row[1:4] for row in atoms], dtype=float))


def periodic_distances(cell, frac):
    diff = frac[:, None, :] - frac[None, :, :]
    diff -= np.rint(diff)
    distances = np.full(diff.shape[:2], np.inf)
    for shift in itertools.product((-1, 0, 1), repeat=3):
        norms = np.linalg.norm((diff + shift) @ cell, axis=-1)
        if shift == (0, 0, 0):
            np.fill_diagonal(norms, np.inf)
        np.minimum(distances, norms, out=distances)
    # If any shift component has magnitude >=2, the projected separation is
    # at least 1.5 times the corresponding interplanar height.
    assert np.min(distances) < 1.5 / np.linalg.norm(np.linalg.inv(cell), axis=0).max()
    return distances


def geometry_sha(cell, frac, symbols):
    # Matches study_tialzr/scripts/vasp_snapshot_reader.py, including byte order.
    lattice = np.rint(cell * 1e7).astype("<i8")
    sites = np.column_stack(([NUMBERS[e] for e in symbols],
                             np.rint(frac * 1e7).astype("<i8") % 10_000_000))
    ordered = sites[np.lexsort(sites[:, ::-1].T)].astype("<i8")
    return hashlib.sha256(lattice.tobytes() + ordered.tobytes()).hexdigest()


def build_solution(host):
    # Nominal lattice scales in angstrom. They initialize single-point candidates.
    if host == "hcp":
        a, c = 2.95, 4.68
        unit = np.array([[a, 0, 0], [-a / 2, a * 3**0.5 / 2, 0], [0, 0, c]])
        basis = np.array([[0, 0, 0], [2 / 3, 1 / 3, 0.5]])
        neighbors, seed = 12, 8711
    else:
        unit = np.eye(3) * 3.30
        basis = np.array([[0, 0, 0], [0.5, 0.5, 0.5]])
        neighbors, seed = 8, 8712
    cell = unit * 4
    frac = np.concatenate([(basis + offset) / 4 for offset in itertools.product(range(4), repeat=3)])
    distances = periodic_distances(cell, frac)
    order = np.argsort(distances, axis=1)
    assert np.all(np.take_along_axis(distances, order[:, neighbors:neighbors + 1], axis=1)
                  - np.take_along_axis(distances, order[:, neighbors - 1:neighbors], axis=1) > 0.01)
    adjacent = order[:, :neighbors]
    counts = np.array([94, 26, 6, 2])
    target = np.outer(counts, counts) - np.diag(counts)
    target *= neighbors
    target = target / (sum(counts) - 1)
    rng = np.random.default_rng(seed)
    base = np.repeat(np.arange(4), counts)
    best = None
    for _ in range(512):
        types = rng.permutation(base)
        edges = types[:, None] * 4 + types[adjacent]
        observed = np.bincount(edges.ravel(), minlength=16).reshape(4, 4)
        loss = np.sum((observed - target)**2 / (1 + target))
        if best is None or loss < best[0]:
            best = (loss, types)
    symbols = [ELEMENTS[i] for i in best[1]]
    return cell, frac, symbols


def main():
    structures = read_index("structures.csv", "task")
    coverage = read_index("coverage_and_core.csv", "directory")
    core = {k: v for k, v in coverage.items() if v["system"] == "Ti-Al-Zr-Si" and v["core_geometry_sha256"]}
    assert len(core) == 12
    pure_si = sorted(k for k, r in coverage.items() if r["system"] == "Si" and r["core_geometry_sha256"])
    selected = set(LOCAL + [pure_si[0]]) | set(core)
    records, xyz, unlabelled, seen = [], [], [], set()

    def add(key, domain, group, symbols, cell, cart, status, source, reference="", expected=""):
        frac = cart @ np.linalg.inv(cell)
        geom = geometry_sha(cell, frac, symbols)
        if expected:
            assert geom == expected, key
        assert geom not in seen and np.linalg.det(cell) > 0
        seen.add(geom)
        dmin = float(np.min(periodic_distances(cell, frac)))
        assert dmin > 1.5
        cell_text = " ".join(format(v, ".17g") for v in cell.ravel())
        header = f'Lattice="{cell_text}" Properties=species:S:1:pos:R:3 pbc="T T T" config_id="{key}" geometry_sha256="{geom}"'
        block = [str(len(symbols)), header]
        block.extend(e + " " + " ".join(format(v, ".17g") for v in p) for e, p in zip(symbols, cart))
        xyz.extend(block)
        if status == "needs_DFT":
            unlabelled.extend(block)
        counts = [symbols.count(e) for e in ELEMENTS]
        records.append([key, domain, group, *counts, status, source, reference, geom, f"{dmin:.5f}"])
        return counts

    archive = AUDIT / "pilot_datasets.zip"
    collected = OUT.parent / "refs/si_zr_core17.extxyz"
    with zipfile.ZipFile(archive) as z, z.open("Ti-Al-Si.extxyz") as binary, collected.open(encoding="utf-8") as extra:
        streams = [(io.TextIOWrapper(binary, encoding="utf-8"), "audit/status_2026-12-01/pilot_datasets.zip::Ti-Al-Si.extxyz"),
                   (extra, collected.relative_to(ROOT).as_posix())]
        for stream, source in streams:
            for meta, cell, symbols, cart in read_xyz(stream):
                key = meta.get("source_directory", meta["config_id"])
                if key not in selected:
                    continue
                c = coverage[key]
                assert meta["source_sha256"] == c["core_source_sha256"]
                assert int(meta["source_step_1based"]) == int(c["core_step_1based"])
                counts = add(key, c["domain"], c["parent_group"], symbols, cell, cart,
                             "DFT_existing", source, meta["config_id"], c["core_geometry_sha256"])
                assert counts == [int(c[e]) for e in ELEMENTS]
    assert len(records) == 24

    pool_dir = OUT.parent / "refs/si_candidate_poscars"
    receipt = json.loads((pool_dir / "source_status.json").read_text(encoding="utf-8"))
    inspected = {r["id"]: r for r in receipt["prepared"]}
    for key in POOL:
        s = structures[key]
        assert not coverage[key]["core_geometry_sha256"]
        src = pool_dir / Path(s["source_poscar"]).name
        sha = hashlib.sha256(src.read_bytes()).hexdigest()
        assert sha == s["source_sha256"] == inspected[key]["sha256"]
        lines = src.read_text(encoding="utf-8").splitlines()
        scale = float(lines[1])
        assert scale > 0 and lines[7].strip().lower() == "direct"
        cell = np.array([line.split() for line in lines[2:5]], dtype=float) * scale
        symbols = np.repeat(lines[5].split(), list(map(int, lines[6].split()))).tolist()
        frac = np.array([line.split()[:3] for line in lines[8:8 + len(symbols)]], dtype=float)
        counts = add(key, s["domain"], s["parent_group"], symbols, cell, frac @ cell,
                     "needs_DFT", src.relative_to(ROOT).as_posix())
        assert counts == [int(s[e]) for e in ELEMENTS]

    for host in ("hcp", "bcc"):
        cell, frac, symbols = build_solution(host)
        group = f"Ti94Al26Zr6Si2_{host}"
        deformation = np.eye(3)
        if host == "hcp":
            deformation *= 0.97**(1 / 3)
            strain = "volume097"
        else:
            deformation[0, 1] = 0.02
            strain = "shear_xy002"
        for variant, lattice in [("base", cell), (strain, cell @ deformation)]:
            add(f"designed/{group}_{variant}", "alloy_bulk" if variant == "base" else "strain",
                group, symbols, lattice, frac @ lattice, "needs_DFT", "build_panel.py")
    for replica in (1, 2):
        key = f"planned/Ti94Al26Zr6Si2_liquid_rep{replica}"
        records.append([key, "liquid", key, 94, 26, 6, 2, "needs_MD_then_DFT", "", "", "", ""])

    (OUT / "scoring_inputs.extxyz").write_text("\n".join(xyz) + "\n", encoding="utf-8")
    (OUT / "unlabelled10.extxyz").write_text("\n".join(unlabelled) + "\n", encoding="utf-8")
    with (OUT.parent / "evaluation_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        evaluation = {r["geometry_sha256"]: r for r in csv.DictReader(f)}
    with (OUT / "evaluation_mapping24.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["si_panel_id", "evaluation_id", "geometry_sha256"])
        for row in records:
            if row[7] == "DFT_existing":
                match = evaluation[row[-2]]
                assert match["source_directory"] == row[0]
                writer.writerow([row[0], match["config_id"], row[-2]])
    with (OUT / "panel.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config_id", "domain", "parent_group", *ELEMENTS, "status",
                         "source", "source_frame_id", "geometry_sha256_1e7", "min_periodic_distance_A"])
        writer.writerows(records)
    assert len(records) == len({r[0] for r in records}) == 36
    print(f"{len(records)} positions, {len(seen)} verified geometries")


if __name__ == "__main__":
    main()
