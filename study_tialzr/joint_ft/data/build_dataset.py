"""Rebuild the grouped, strict Ti-Al-Zr fine-tuning split from two VASP series."""
import csv
import gzip
import hashlib
import json
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
STUDY = OUT.parents[1]
ROOT = STUDY.parent
AUDIT = ROOT / "audit/status_2026-12-01"
LEGACY = STUDY / "analysis/fm_pair_panel/refs/legacy_fast_202610"
NEW = STUDY / "joint_ft/source_audit/accepted_sqs/holdout.extxyz"
sys.path.insert(0, str(STUDY / "analysis/fm_pair_panel/si"))
from build_panel import geometry_sha

RMS_A = 0.035
MAX_A = 0.10
STRAIN = 0.002
FORCE_COMPONENT_RMSE = 0.05
FORCE_MAX_VECTOR = 0.25
GPA_PER_EV_A3 = 160.21766208
ELEMENTS = ("Ti", "Al", "Zr")
FRESH_FAMILY = "alpha_Ti|Ti94Al19Zr15"
TRAIN_STRAIN = "alpha_Ti|Ti114Al6Zr8"


def read_csv(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_source(path, source, structures, status, membership, source_hashes):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for size in f:
            m = dict(t.split("=", 1) for t in shlex.split(next(f)) if "=" in t)
            atoms = [next(f).split() for _ in range(int(size))]
            symbols = np.array([r[0] for r in atoms])
            if set(symbols) != set(ELEMENTS):
                continue
            assert m["pbc"] == "T T T" and m["Properties"] == "species:S:1:pos:R:3:forces:R:3"
            values = np.asarray([r[1:] for r in atoms], dtype=float)
            lattice = np.fromstring(m["Lattice"], sep=" ").reshape(3, 3)
            volume = np.linalg.det(lattice)
            assert np.isfinite(values).all() and volume > 0 and np.isfinite(volume)
            stress = np.fromstring(m["stress"], sep=" ")
            assert len(stress) == 9 and np.isfinite(float(m["energy"])) and np.isfinite(stress).all()
            frac = values[:, :3] @ np.linalg.inv(lattice)
            geom = geometry_sha(lattice, frac, symbols)
            if source == "october":
                directory = m["domain"] + "/" + m["source"]
                step = int(m["step"])
                srcfile = str(path.relative_to(ROOT).as_posix())
                sha = source_hashes[srcfile]
                state = status[directory]["status"]
                qc = "" if (state == "DONE" and status[directory]["last_frame_broken"] == "False" and
                            status[directory]["stress_ok"] == "True") else "october_quality_" + state
                identity = f"oct/{directory}/{step}@{geom[:16]}"
            else:
                directory = m["source_directory"]
                step = int(m["source_step_1based"])
                srcfile, sha = m["source_relative"], m["source_sha256"]
                state, qc = "SCF_verified", ""
                identity = "dec/" + m["config_id"]
                if directory in membership and membership[directory] not in {"train","validation","test"}:
                    raise ValueError(directory)
            info = structures[directory]
            counts = tuple(np.count_nonzero(symbols == s) for s in ELEMENTS)
            assert counts == tuple(int(info[s]) for s in ELEMENTS)
            parent = info["parent_group"]
            # Compressed and equilibrium copies of a liquid at the same T share ancestry.
            group = "|".join(parent.split("|")[:-1]) if info["domain"] == "liquid" else parent
            row = dict(config_id=identity, source_protocol=source, source_file=srcfile, source_sha256=sha,
                       source_directory=directory, source_step=step, source_state=state,
                       geometry_sha256=geom, original_geometry_sha256=m.get("geometry_sha256",""),
                       topology=info["topology"], parent_group=parent, split_group=group,
                       domain=info["domain"], nTi=counts[0], nAl=counts[1], nZr=counts[2],
                       historical_split=membership.get(directory,""), decision=qc,
                       representative="", distance_rms_A="", distance_max_A="", principal_strain="",
                       force_component_rmse_eV_A="", max_atom_force_difference_eV_A="",
                       abs_energy_difference_meV_atom="", max_stress_difference_GPa="",
                       geometry_only_neighbours_rejected=0,
                       split="", use_energy=int(source == "december"), use_virial=int(source == "december"))
            yield row, m, symbols, values, lattice, frac


def near(first, second):
    a, b = first[4], second[4]
    u, stretch, vh = np.linalg.svd(np.linalg.solve(a,b))
    strain = float(np.max(np.abs(np.log(stretch))))
    if strain > STRAIN:
        return None
    f, g = first[5], second[5]
    symbols, other = first[2], second[2]

    def residual(shift, order):
        dx = f - g[order] - shift
        dx -= np.rint(dx)
        dx -= dx.mean(axis=0)
        lengths = np.linalg.norm(dx @ a, axis=1)
        rms, largest = float(np.sqrt(np.mean(lengths**2))), float(np.max(lengths))
        if rms <= RMS_A and largest <= MAX_A:
            # Map Cartesian labels of the second cell into the first orientation.
            rotation = u @ vh
            assert np.linalg.det(rotation) > 0
            delta_force = first[3][:,3:] - second[3][order,3:] @ rotation.T
            delta_energy = abs(float(first[1]["energy"]) - float(second[1]["energy"]))
            stress_a = np.fromstring(first[1]["stress"], sep=" ").reshape(3,3)
            stress_b = np.fromstring(second[1]["stress"], sep=" ").reshape(3,3)
            delta_stress = stress_a - rotation @ stress_b @ rotation.T
            return dict(distance_rms_A=rms, distance_max_A=largest, principal_strain=strain,
                        force_component_rmse_eV_A=float(np.mean(delta_force**2)**0.5),
                        max_atom_force_difference_eV_A=float(np.linalg.norm(delta_force,axis=1).max()),
                        abs_energy_difference_meV_atom=1000*delta_energy/len(f),
                        max_stress_difference_GPa=GPA_PER_EV_A3*float(np.max(np.abs(delta_stress))))

    if np.array_equal(symbols, other):
        result = residual(f[0]-g[0], np.arange(len(g)))
        if result is not None:
            return result
    # Bijective, element-preserving assignment; allow a common periodic translation.
    rare = min(ELEMENTS, key=lambda s: np.count_nonzero(symbols == s))
    idx = np.flatnonzero(symbols == rare)
    jdx = np.flatnonzero(other == rare)
    sample = np.array([np.flatnonzero(symbols == s)[0] for s in ELEMENTS])
    for j in jdx:
        shift = f[idx[0]] - g[j]
        trial = f[sample,None,:] - shift - g[None,:,:]
        trial -= np.rint(trial)
        distance = np.linalg.norm(trial @ a, axis=2)
        distance[symbols[sample,None] != other[None,:]] = np.inf
        if np.max(distance.min(axis=1)) > 2*MAX_A:
            continue
        dif = f[:,None,:] - shift - g[None,:,:]
        dif -= np.rint(dif)
        dist = np.linalg.norm(dif @ a, axis=2)
        dist[symbols[:,None] != other[None,:]] = np.inf
        order = dist.argmin(axis=1)
        if len(np.unique(order)) == len(order):
            result = residual(shift, order)
            if result is not None:
                return result
    return None


def assign(group, topology, old):
    if group == FRESH_FAMILY:
        assert not old
        return "test"
    if old:
        return old
    if group == TRAIN_STRAIN:
        return "train"
    if topology in ("beta_Ti","C11b_Al2Ti","Al2Ti"):
        return "test"
    if topology == "gamma_TiAl":
        return "validation"
    if topology == "Ti7Al2Zr":
        return "validation" if group.endswith("|2412") else "train"
    if topology == "TiAlZr":
        return "test" if group.endswith("|2223") else "train"
    # Supplement the known gamma validation family with unseen alpha SQS compositions.
    rank = int.from_bytes(hashlib.sha256(("joint-v1|"+group).encode()).digest()[:4], "big")
    return "validation" if rank % 5 == 0 else "train"


def output_frame(item):
    row, m, symbols, values = item[:4]
    headers = [f'Lattice="{m["Lattice"]}"', 'Properties=species:S:1:pos:R:3:forces:R:3', 'pbc="T T T"',
               'energy='+m["energy"], 'stress="'+m["stress"]+'"']
    for name in ("free_energy","E_sigma0_eV"):
        if name in m:
            headers.append(name+"="+m[name])
    for name in ("config_id","domain","topology","source_protocol","source_directory","source_sha256","source_step",
                 "geometry_sha256","split_group","parent_group","use_energy","use_virial"):
        headers.append(name+"="+json.dumps(row[name],ensure_ascii=True))
    body = [s+" "+" ".join(format(float(v),".17g") for v in vals) for s,vals in zip(symbols,values)]
    return "\n".join([str(len(symbols))," ".join(headers),*body])+"\n"


def main():
    structures = {r["task"]:r for r in read_csv(AUDIT/"structures.csv")}
    statefile = LEGACY/"dft_analysis_step2.csv"
    status = {r["category"]+"/"+r["structure"]:r for r in read_csv(statefile,";")}
    members = read_csv(STUDY/"data/membership.csv")
    historical = {r["parent"]:r["split"] for r in members}
    assert len({(r["parent"],r["split"]) for r in members}) == len(historical)
    sources = [(LEGACY/"fast_dataset_log.extxyz.gz","october"),(STUDY/"data/stage_all.extxyz.gz","december"),
               (NEW,"december")]
    source_hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in
                     [*[p for p,s in sources],statefile,AUDIT/"structures.csv",STUDY/"data/membership.csv"]}
    all_frames = [frame for path,name in sources for frame in read_source(path,name,structures,status,historical,source_hashes)]
    assert len({f[0]["config_id"] for f in all_frames}) == len(all_frames)
    accepted = [f for f in all_frames if not f[0]["decision"]]
    accepted.sort(key=lambda x:(x[0]["source_protocol"] != "december",
                                x[1].get("source_stage","singlepoint") != "singlepoint", x[0]["source_directory"],
                                x[0]["source_step"],x[0]["config_id"]))
    groups = defaultdict(list)
    for f in accepted:
        row = f[0]
        old = historical.get(row["source_directory"],"")
        row["split"] = assign(row["split_group"],row["topology"],old)
        groups[row["split_group"]].append(row)
    for name, rows in groups.items():
        frozen = {r["historical_split"] for r in rows if r["historical_split"]}
        if frozen:
            assert len(frozen)==1
            for row in rows:
                row["split"] = next(iter(frozen))
        assert len({r["split"] for r in rows})==1
    kept = defaultdict(list)
    for f in accepted:
        row=f[0]
        composition=tuple(row["n"+s] for s in ELEMENTS)
        nearby = None
        exact = None
        for k in kept[composition]:
            distance = near(f,k)
            if distance is None:
                continue
            if row["split"] != k[0]["split"]:
                raise ValueError(f'Cross-split neighbours: {row["config_id"]} {k[0]["config_id"]}')
            compatible = (distance["force_component_rmse_eV_A"] <= FORCE_COMPONENT_RMSE and
                          distance["max_atom_force_difference_eV_A"] <= FORCE_MAX_VECTOR)
            if distance["distance_max_A"] < 2e-6 and distance["principal_strain"] < 1e-7:
                decision = "same_geometry" if compatible else "exact_force_conflict"
                exact = (decision, k[0]["config_id"], distance)
                break
            if compatible and nearby is None:
                nearby = ("near_duplicate", k[0]["config_id"], distance)
            if not compatible:
                row["geometry_only_neighbours_rejected"] += 1
        selected_match = exact or nearby
        if selected_match:
            decision, representative, distance = selected_match
            row.update(decision=decision, representative=representative, **distance)
        else:
            row["decision"]="kept"
            kept[composition].append(f)
    selected=[f for f in accepted if f[0]["decision"]=="kept"]
    for split in ["train","validation","test"]:
        blob="".join(output_frame(f) for f in selected if f[0]["split"]==split)
        assert blob
        encoded = blob.encode()
        path = OUT/(split+".extxyz")
        if not path.exists() or path.read_bytes() != encoded:
            pending = path.with_suffix(".pending")
            pending.write_bytes(encoded)
            pending.replace(path)
    with (OUT/"manifest.csv").open("w",encoding="utf-8",newline="") as out:
        fields=list(all_frames[0][0])
        w=csv.DictWriter(out,fieldnames=fields); w.writeheader();w.writerows(f[0] for f in all_frames)
    rows=[f[0] for f in all_frames]
    check_groups = {(r["split_group"],r["split"]) for r in rows if r["decision"] == "kept"}
    assert len(check_groups) == len({g for g,s in check_groups})
    kept_by_id = {r["config_id"]:r for r in rows if r["decision"] == "kept"}
    inspected = [r for r in rows if r["representative"]]
    for r in inspected:
        assert kept_by_id[r["representative"]]["split"] == r["split"]
        if r["decision"] != "exact_force_conflict":
            assert r["force_component_rmse_eV_A"] <= FORCE_COMPONENT_RMSE
            assert r["max_atom_force_difference_eV_A"] <= FORCE_MAX_VECTOR
    dec_dec = [r for r in inspected if r["source_protocol"] == "december" and
               kept_by_id[r["representative"]]["source_protocol"] == "december"]
    dec_checks = {}
    for key in ("abs_energy_difference_meV_atom","max_stress_difference_GPa"):
        if dec_dec:
            r = max(dec_dec, key=lambda r: r[key])
            dec_checks[key] = dict(max=r[key],median=float(np.median([r[key] for r in dec_dec])),
                                   config_id=r["config_id"], representative=r["representative"])
    initial_test = set((OUT.parent/"source_audit/v1_geometry_only/test_ids.txt").read_text().splitlines())
    current_test = {r["config_id"] for r in kept_by_id.values() if r["split"]=="test"}
    summary={"version":"joint-ternary-v2-force-aware","source_sha256":source_hashes,"n_input":len(rows),"n_kept":len(selected),
             "input_source":dict(Counter(r["source_protocol"] for r in rows)),
             "decisions":dict(Counter(r["decision"] for r in rows)),
             "groups_per_split":dict(Counter(s for g,s in check_groups)),
             "v1_test_panel":{"total":len(initial_test),"retained":len(initial_test & current_test),
                              "missing_ids":sorted(initial_test-current_test)},
             "removed_december_december":{"frames":len(dec_dec),**dec_checks},
             "splits":{sp:dict(Counter(f[0]["domain"] for f in selected if f[0]["split"]==sp)) for sp in
                       ("train","validation","test")},
             "split_sources":{sp:dict(Counter(f[0]["source_protocol"] for f in selected if f[0]["split"]==sp)) for sp in
                       ("train","validation","test")},
             "near_limits":{"rms_A":RMS_A,"max_A":MAX_A,"max_abs_principal_log_strain":STRAIN,
                            "F_component_RMSE_eV_A":FORCE_COMPONENT_RMSE,"F_max_vector_eV_A":FORCE_MAX_VECTOR},
             "file_sha256":{p.name:digest(p) for p in [OUT/"train.extxyz",OUT/"validation.extxyz",OUT/"test.extxyz",OUT/"manifest.csv"]}}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(summary["splits"]), len(selected))


if __name__ == "__main__":
    main()
