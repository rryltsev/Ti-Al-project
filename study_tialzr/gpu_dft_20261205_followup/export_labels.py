"""Write a checked increment against the frozen joint Ti-Al-Zr v2 manifest."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

from validate import read_attempt, require, sha


SPLITS = ("train", "validation", "test", "external")
# Matches the ASE CODATA-2014 convention used for the December labels.
KBAR_TO_EV_A3 = 0.1 / 160.21766208


def lattice_string(rows):
    return " ".join(format(x, ".17g") for row in rows for x in row)


def render(row, symbols, frame, meta):
    cell, raw = frame["cell"], frame["stress"]
    # ASE orders the six independent components xx, yy, zz, yz, xz, xy.
    stress = [[-KBAR_TO_EV_A3*raw[min(i,j)][max(i,j)] for j in range(3)] for i in range(3)]
    fields = ['Lattice="' + lattice_string(cell) + '"', "Properties=species:S:1:pos:R:3:forces:R:3",
              'pbc="T T T"', 'stress="' + lattice_string(stress) + '"',
              'vasp_stress_kbar_rowmajor="' + lattice_string(raw) + '"']
    fields.extend(key + "=" + format(value, ".17g") for key, value in
                  (("energy", frame["toten"]), ("free_energy", frame["toten"]), ("E_sigma0_eV", frame["sigma0"])))
    fields.extend(key + "=" + json.dumps(value, ensure_ascii=True) for key, value in meta.items())
    lines = [str(len(symbols)), " ".join(fields)]
    for sym, pos, force in zip(symbols, frame["positions"], frame["forces"]):
        cart = [sum(pos[i] * cell[i][j] for i in range(3)) for j in range(3)]
        lines.append(sym + " " + lattice_string([cart, force]))
    return "\n".join(lines) + "\n"


def bind(mapping, key, value, name):
    previous = mapping.setdefault(key, value)
    require(previous == value, "Conflicting frozen " + name + ": %s (%s / %s)" % (key, previous, value))


def prior_membership(frozen):
    groups, parents, directories, geometries = {}, {}, {}, defaultdict(list)
    with frozen.open(newline="", encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            if not r["split"]:
                continue  # October PARTIAL records have no accepted labels or frozen assignment.
            require(r["split"] in SPLITS[:3], "Unknown frozen split")
            bind(groups, r["split_group"], r["split"], "split group")
            bind(parents, r["parent_group"], r["split"], "parent group")
            bind(directories, r["source_directory"], (r["parent_group"], r["split_group"], r["split"]), "source directory")
            geometries[r["geometry_sha256"]].append(r)
    return groups, parents, directories, geometries


def select_indices(size):
    n = min(4, size)
    return [0] if n == 1 else [round(i*(size-1)/(n-1)) for i in range(n)]


def export(manifest, outdir, frozen=None):
    """Export only accepted paths recorded by the GPU worker, independent of queue state."""
    frozen = frozen or manifest.with_name("frozen_v2.csv")
    groups, parents, dirs, history = prior_membership(frozen)
    require(not outdir.exists(), "Choose a fresh output directory for this export snapshot")
    manifest_bytes = manifest.read_bytes()
    rows = [json.loads(line) for line in manifest_bytes.splitlines() if line.strip()]
    require(rows, "The accepted-result manifest is empty")
    ids = set()
    for r in rows:
        config = r["config_id"]
        require(config and config not in ids, "Duplicate config ID in the result manifest: " + str(config))
        ids.add(config)
        group, parent, split = r["split_group"], r["parent_group"], r["split"]
        require(parent and group and split in SPLITS, "Incomplete lineage or unknown split")
        bind(groups, group, split, "split group")
        bind(parents, parent, split, "parent group")
        source = r.get("source")
        if source and source in dirs:
            require(dirs[source] == (parent, group, split), "Frozen source lineage mismatch: " + source)

    import hashlib
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    seen, audit, counters = {}, [], Counter()
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(outdir.parent)) as temp:
        stage = Path(temp) / "export"
        stage.mkdir()
        for split in SPLITS:
            (stage / (split + ".extxyz")).touch()
        for r in sorted(rows, key=lambda x: x["config_id"]):
            folder = Path(r["workdir"])
            if not folder.is_absolute():
                folder = manifest.parent / folder
            summary, symbols, frames = read_attempt(folder, r["mode"],gpu_run=r["hardware"]=="GPU")
            require(not r.get("vasp_xml_sha256") or r["vasp_xml_sha256"] == summary["vasp_xml_sha256"],
                    "XML changed since acceptance: " + str(folder))
            # Record cross-split overlaps even at unselected intermediate steps.
            selected = set(select_indices(len(frames)))
            for i, f in enumerate(frames):
                geom, split = f["geometry_sha256"], r["split"]
                frozen_hits = history.get(geom, [])
                prior_splits = {v["split"] for v in frozen_hits}
                require(not prior_splits or prior_splits == {split}, "Geometry intersects another frozen split: " + geom)
                if geom in seen:
                    require(seen[geom][0] == split, "New geometry in two splits: " + geom)
                else:
                    seen[geom] = [split, False]
                decision = "unselected_trajectory_step"
                filename = ""
                kept = [v for v in frozen_hits if v["decision"] == "kept"]
                if i in selected:
                    if seen[geom][1]:
                        decision = "duplicate_in_increment"
                    elif any(v["use_energy"] == "1" and v["use_virial"] == "1" for v in kept):
                        decision = "already_fully_labelled"
                    elif kept:
                        decision, filename = "replace_force_only", "replace-" + split + ".extxyz"
                    else:
                        decision, filename = "add", split + ".extxyz"
                entry = dict(config_id=r["config_id"], source_step=i+1, split=split, parent_group=r["parent_group"],
                             split_group=r["split_group"], geometry_sha256=geom, decision=decision, file=filename,
                             frozen_matches=[v["config_id"] for v in frozen_hits],
                             replaces=[v["config_id"] for v in kept] if decision == "replace_force_only" else [],
                             source=str(folder / "vasprun.xml"), source_sha256=summary["vasp_xml_sha256"])
                if filename:
                    seen[geom][1] = True
                    metadata = dict(config_id=r["config_id"] + "@" + geom[:16], geometry_sha256=geom,
                                    parent_group=r["parent_group"], split_group=r["split_group"], split=split,
                                    source_protocol="december", source_hardware=r["hardware"],source_job=r["job"],
                                    source_stage=r["mode"], source_step=i+1,
                                    source_directory=r.get("source") or r["config_id"], source_sha256=summary["vasp_xml_sha256"],
                                    use_energy=1, use_virial=1)
                    for key in ("domain", "topology"):
                        if r.get(key):
                            metadata[key] = r[key]
                    with (stage / filename).open("a", encoding="utf-8", newline="\n") as stream:
                        stream.write(render(r, symbols, f, metadata))
                audit.append(entry)
                counters[decision] += 1
        with (stage / "membership.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for entry in audit:
                stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
        result = dict(frames=dict(counters), frozen_overlap_steps=sum(bool(r["frozen_matches"]) for r in audit),
                      replacement_policy="Replace each listed frozen config_id with its same-split replacement; append only add records.",
                      source_manifest_sha256=manifest_hash, frozen_manifest_sha256=sha(frozen),
                      files={p.name: sha(p) for p in sorted(stage.iterdir())})
        (stage / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        stage.rename(outdir)
    return result
