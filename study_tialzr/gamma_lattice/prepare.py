"""Prepare paired random decorations of an L1_0 conventional supercell for Table 4."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import write


ROOT = Path(__file__).resolve().parent
ELEMENTS = ("Ti", "Al", "Zr")
SEEDS = (1729, 9173)
REPEAT = 4
N = 4 * REPEAT ** 3


def counts_near(composition):
    target = np.array([composition[s] for s in ELEMENTS]) * N / 100
    # Largest-remainder allocation minimizes unweighted squared count deviation at fixed total.
    counts = np.floor(target).astype(int)
    ranks = np.argsort(-(target - counts), kind="stable")
    counts[ranks[:N - counts.sum()]] += 1
    return dict(zip(ELEMENTS, map(int, counts)))


def main():
    ideal = Atoms("Ti2Al2", cell=(4., 4., 4.075), pbc=True,
                  scaled_positions=[(0,0,0), (.5,.5,0), (.5,0,.5), (0,.5,.5)])
    template = ideal.repeat((REPEAT,) * 3)
    sublattice = np.array(template.get_chemical_symbols())
    template.set_array("sublattice", sublattice)
    rows, frames, cases = [], [], []
    source = ROOT.parent / "references" / "experimental_lattice.csv"
    with source.open(encoding="utf-8") as stream:
        experiments = list(csv.DictReader(stream))
    for exp in experiments:
        composition = {s: float(exp[s + "_at_pct"]) for s in ELEMENTS}
        uncertainty = {s: float(exp[s + "_uncertainty_at_pct"]) for s in ELEMENTS}
        counts = counts_near(composition)
        composition_model = {s: count * 100 / N for s, count in counts.items()}
        within = {s: abs(composition_model[s] - composition[s]) <= uncertainty[s] for s in ELEMENTS}
        rows.append(dict(alloy=exp["alloy"], composition_exp_at_pct=composition, uncertainty_at_pct=uncertainty,
                         counts=counts, composition_model_at_pct=composition_model, within_reported_interval=within,
                         a_A=float(exp["a_A"]), a_uncertainty_A=float(exp["a_uncertainty_A"]),
                         c_A=float(exp["c_A"]), c_uncertainty_A=float(exp["c_uncertainty_A"])))
        for seed in SEEDS:
            rng = np.random.Generator(np.random.PCG64(seed))
            ti_order = rng.permutation(np.flatnonzero(sublattice == "Ti"))
            al_order = rng.permutation(np.flatnonzero(sublattice == "Al"))
            atoms = template.copy()
            atoms.symbols[ti_order[:counts["Zr"]]] = "Zr"
            atoms.symbols[al_order[:len(al_order) - counts["Al"]]] = "Ti"
            if {s: atoms.get_chemical_symbols().count(s) for s in ELEMENTS} != counts:
                raise RuntimeError("Decorated composition differs from requested counts")
            name = f'{exp["alloy"]}-s{seed}'
            atoms.info.update(config_id=name, alloy=exp["alloy"], seed=seed)
            frames.append(atoms)
            cases.append(dict(id=name, alloy=exp["alloy"], seed=seed, n_zr_on_ti=counts["Zr"],
                              n_ti_on_al=len(al_order) - counts["Al"]))
    coords = ROOT / "inputs.extxyz"
    with coords.open("w", encoding="utf-8", newline="\n") as stream:
        write(stream, frames, format="extxyz")
    spec = dict(source="https://doi.org/10.3390/cryst12091184", table=4, anneal_degC=1100, anneal_h=200,
                measurement="Quenched multiphase alloy, gamma phase compositions and room-temperature lattice parameters.",
                purpose="External trend along three measured near-constant-Al compositions; fixed chemical occupations at 0 K.",
                seeds=SEEDS, repeat=REPEAT, input_file=coords.name, input_sha256=hashlib.sha256(coords.read_bytes()).hexdigest(),
                occupation="Zr substitutes exclusively on the Ti sublattice. Ti fills excess sites on the Al sublattice. "
                           "Each seed fixes an independent permutation of each sublattice, shared across the three "
                           "compositions. No equilibration of chemical occupancies or correlation matching.",
                initial_a_A=4.0, initial_c_A=4.075, input_cell="4x4x4 conventional L10, four atoms per cell",
                experiments=rows, cases=cases,
                adjacent_experiment=dict(alloy="Z7", composition_at_pct=dict(Ti=39.9,Al=46.7,Zr=13.4),
                    uncertainty_at_pct=dict(Ti=0.4,Al=0.4,Zr=0.2), a_A=4.1051, c_A=4.1094,
                    a_uncertainty_A=0.0002, c_uncertainty_A=0.0002,
                    comment="Fourth Table 4 gamma-phase specimen near the Z4 composition; contextual only."))
    (ROOT / "spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    for r in rows:
        print(r["alloy"], r["counts"], r["composition_model_at_pct"], r["within_reported_interval"])


if __name__ == "__main__":
    main()
