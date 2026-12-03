"""Select and export the fixed 36 Ti–Al–Zr and four Ti–Al–Si geometries."""
from collections import Counter
import csv
import gzip
import hashlib
from pathlib import Path
import shlex
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
ROOT = BASE.parents[2]
sys.path.insert(0, str(BASE / "si"))
from build_panel import geometry_sha


def read_csv(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def read_blocks(f):
    for n in f:
        meta = dict(x.split("=",1) for x in shlex.split(next(f)))
        yield meta, [next(f).split() for _ in range(int(n))]


def main():
    audit = ROOT / "audit/status_2026-12-01/structures.csv"
    data = {r["task"]:r for r in read_csv(audit) if r["system"]=="Ti-Al-Zr"}
    assert len(data)==175
    statuses = {r["category"]+"/"+r["structure"]:r for r in read_csv(BASE/"refs/legacy_fast_202610/dft_analysis_step2.csv",";")}
    primary = {r["source_directory"] for r in read_csv(BASE/"evaluation_manifest.csv")}
    strain = [k for k in data if k.startswith("strain/")]
    parents = {data[k]["parent_group"] for k in strain}
    fixed = [k for k in data if k.startswith("sqs_mod/") and data[k]["parent_group"] in parents]
    assert len(strain)==len(fixed)==4
    chosen = []
    for domain,size in [("strain",4),("sqs_mod",8),("sqs_md",8),("liquid",8),("defect",8)]:
        inc = list(fixed) if domain=="sqs_mod" else []
        pool = [k for k,r in data.items() if r["domain"]==domain]
        while len(inc)<size:
            used = Counter(data[k]["parent_group"] for k in inc)
            topology = Counter(data[k]["topology"] for k in inc)
            inc.append(min(set(pool)-set(inc),key=lambda k:(k in primary,used[data[k]["parent_group"]],
                               topology[data[k]["topology"]], hashlib.sha256(("20261203|secondary|"+k).encode()).digest(),k)))
        chosen.extend(inc)
    archive = BASE/"refs/legacy_fast_202610/fast_dataset_log.extxyz.gz"
    frames = {}
    with gzip.open(archive,"rt",encoding="utf-8") as f:
        for meta,atoms in read_blocks(f):
            k = meta["domain"]+"/"+meta["source"]
            if k in chosen and (k not in frames or int(meta["step"])<int(frames[k][0]["step"])):
                frames[k] = meta,atoms
    assert set(frames)==set(chosen)
    blind,refs,manifest,seen = [],[],[],set()

    def add(k, info, meta, atoms, cohort, state, step, source):
        cell = np.fromstring(meta["Lattice"],sep=" ").reshape(3,3)
        symbols = [r[0] for r in atoms]
        cart = np.array([r[1:4] for r in atoms],dtype=float)
        geom = geometry_sha(cell,cart@np.linalg.inv(cell),symbols)
        assert geom not in seen and meta["pbc"] == "T T T" and np.linalg.det(cell)>0
        seen.add(geom)
        for el in ("Ti","Al","Zr","Si"):
            assert symbols.count(el)==int(info[el])
        # The source XML uses rounded fractional positions at half-quantization steps.
        # A Cartesian round-trip may select the adjacent rounding bin. Preserve
        # the original source ID and hash alongside the Cartesian-derived hash.
        source_geom = meta.get("geometry_sha256", geom)
        eid = meta.get("config_id",k+"@"+geom[:16])
        header=f'Lattice="{meta["Lattice"]}" pbc="T T T" config_id="{eid}"'
        blind.extend([str(len(atoms)),header+" Properties=species:S:1:pos:R:3",*[" ".join(r[:4]) for r in atoms]])
        assert meta["Properties"]=="species:S:1:pos:R:3:forces:R:3" and len(meta["stress"].split())==9
        assert np.all(np.isfinite(np.array([r[4:7] for r in atoms],dtype=float)))
        assert np.all(np.isfinite(np.array([meta["energy"]]+meta["stress"].split(),dtype=float)))
        ref_head=header+f' Properties=species:S:1:pos:R:3:forces:R:3 energy={meta["energy"]} stress="{meta["stress"]}"'
        refs.extend([str(len(atoms)),ref_head,*[" ".join(r) for r in atoms]])
        manifest.append(dict(config_id=eid,cohort=cohort,source=source,source_directory=k,source_step0=step,
                             source_state=state,domain=info["domain"],topology=info["topology"],parent_group=info["parent_group"],
                             composition=info["system"],**{"n"+el:info[el] for el in ("Ti","Al","Zr","Si")},
                             geometry_sha256=source_geom,cartesian_roundtrip_sha256=geom,directory_in_main_panel=int(k in primary)))

    for k in chosen:
        m,a=frames[k]
        add(k,data[k],m,a,"TiAlZr_legacy36",statuses[k]["status"],m["step"],archive.name)
    filename=BASE/"refs/new_complete_20261203_1150.extxyz"
    all_dirs={r["task"]:r for r in read_csv(audit)}
    with filename.open(encoding="utf-8") as f:
        for m,a in read_blocks(f):
            k=m["source_directory"]
            add(k,all_dirs[k],m,a,"TiAlSi_new4","verified",int(m["source_step_1based"])-1,filename.name)
    assert len(seen)==40
    for name,lines in [("secondary_inputs",blind),("secondary_refs",refs)]:
        (OUT/(name+".extxyz")).write_text("\n".join(lines)+"\n",encoding="utf-8")
    with (OUT/"secondary_manifest.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print(hashlib.sha256((OUT/"secondary_inputs.extxyz").read_bytes()).hexdigest(),len(seen))


if __name__=="__main__":
    main()
