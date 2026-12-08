"""Count physical structures, supervised labels and grouped coverage in the frozen EXTXYZ splits."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import shlex

SPLITS = ("train", "validation", "test", "external")
ELEMENTS = ("Ti", "Al", "Zr")


def initial_family(header, domain):
    if domain.startswith("liquid"):
        return "liquid"
    # Matches the case naming in the manifests. This names the starting
    # prototype; it is not a structure classifier for relaxed geometries.
    name = header.get("topology") or header.get("source_directory") or header["config_id"]
    for fragment, family in (("alpha2", "alpha2-D019"), ("gamma_", "gamma-L10"),
                             ("alpha_", "alpha-HCP"), ("beta_", "beta-BCC"),
                             ("D022", "D022"), ("C11b", "C11b"), ("fcc_Al", "fcc-Al"),
                             ("mp-1064892", "MP-1064892"), ("mp-1215242", "MP-1215242")):
        if fragment in name:
            return family
    raise ValueError(f"Unknown initial family: {name}")


def det(a):
    return (a[0]*(a[4]*a[8]-a[5]*a[7]) - a[1]*(a[3]*a[8]-a[5]*a[6])
            + a[2]*(a[3]*a[7]-a[4]*a[6]))


def frames(dataset):
    index = {r["config_id"]: r for r in
             map(json.loads, (dataset/"membership.jsonl").read_text().splitlines())}
    rows = []
    files = [dataset/"all.extxyz"] if (dataset/"all.extxyz").exists() else [dataset/f"{s}.extxyz" for s in SPLITS]
    for file in files:
        with file.open(encoding="utf-8") as stream:
            while number := stream.readline():
                n = int(number)
                h = dict(token.split("=", 1) for token in shlex.split(next(stream)))
                config = h["config_id"]
                rec = index.pop(config)
                split = rec["split"] if file.name == "all.extxyz" else file.stem
                assert rec["split"] == split and rec["geometry_sha256"] == h["geometry_sha256"]
                assert h["Properties"] == "species:S:1:pos:R:3:forces:R:3"
                lattice = list(map(float,h["Lattice"].split()))
                volume = abs(det(lattice))
                assert volume > 0 and h["pbc"] == "T T T"
                counts = Counter()
                max_force = 0.
                for _ in range(n):
                    symbol, *fields = next(stream).split()
                    assert symbol in ELEMENTS and len(fields) == 6
                    values = list(map(float,fields))
                    assert all(math.isfinite(v) for v in values)
                    counts[symbol] += 1
                    max_force = max(max_force,math.hypot(*values[-3:]))
                assert len(counts) == 3
                atoms = tuple(counts[e] for e in ELEMENTS)
                divisor = math.gcd(*atoms)
                formula = "".join(e+(str(c//divisor) if c//divisor > 1 else "")
                                  for e,c in zip(ELEMENTS,atoms))
                use_e, use_s = int(h["use_energy"]),int(h["use_virial"])
                assert (use_e,use_s) == (int(rec["use_energy"]),int(rec["use_virial"]))
                if use_e:
                    assert math.isfinite(float(h["energy"]))
                if use_s:
                    stress = list(map(float,h["stress"].split()))
                    assert len(stress) in (6,9) and all(map(math.isfinite,stress))
                source = rec["origin"]
                if source == "frozen_v2":
                    source += "_" + h["source_protocol"]
                domain = h["domain"]
                rows.append(dict(config_id=config,split=split,domain=domain,
                           dataset_role=rec.get("dataset_role", "curated"),
                           initial_family=initial_family(h,domain),source=source,
                           composition=formula,**dict(zip(("Ti","Al","Zr"),atoms)),
                           **{e+"_at_pct":round(100*counts[e]/n,8) for e in ELEMENTS},
                           atoms=n,energy=use_e,stress=use_s,full=int(use_e and use_s),
                           parent_group=h["parent_group"],split_group=h["split_group"],
                           geometry_sha256=h["geometry_sha256"],volume_A3_per_atom=volume/n,
                           max_force_eV_A=max_force))
    assert not index
    assert len({r["geometry_sha256"] for r in rows}) == len(rows)
    for key in ("split_group","parent_group"):
        seen={}
        for r in rows:
            assert seen.setdefault(r[key],r["split"])==r["split"]
    return rows


def summarize(rows):
    unique = lambda key: len({r[key] for r in rows})
    full = [r for r in rows if r["full"]]
    train = [r for r in rows if r["split"]=="train"]
    trainfull = [r for r in train if r["full"]]
    return dict(frames=len(rows),full=len(full),force_only=sum(not r["energy"] and not r["stress"] for r in rows),
                curated=sum(r["dataset_role"]=="curated" for r in rows),
                approved_train=sum(r["dataset_role"]=="curated" for r in train),
                atoms=sum(r["atoms"] for r in rows),compositions=unique("composition"),
                split_groups=unique("split_group"),parents=unique("parent_group"),
                full_parents=len({r["parent_group"] for r in full}),
                **{s:sum(r["split"]==s for r in rows) for s in SPLITS},
                train_full=len(trainfull), train_parents=len({r["parent_group"] for r in train}),
                train_full_parents=len({r["parent_group"] for r in trainfull}))


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(dataset,output):
    output.mkdir(exist_ok=True,parents=True)
    for file,digest in json.loads((dataset/"summary.json").read_bytes())["files"].items():
        assert hashlib.sha256((dataset/file).read_bytes()).hexdigest()==digest,file
    rows=frames(dataset)
    write_csv(output/"frames.csv",rows)
    for key in ("split","domain","source","initial_family","composition"):
        groups=defaultdict(list)
        for r in rows:
            groups[r[key]].append(r)
        table=[]
        for val,subset in sorted(groups.items(),key=lambda kv:(-len(kv[1]),kv[0])):
            record={key:val}
            if key=="composition":
                record.update({e+"_at_pct":subset[0][e+"_at_pct"] for e in ELEMENTS})
            record.update(summarize(subset))
            table.append(record)
        write_csv(output/(key+".csv"),table)
    write_csv(output/"train_full_by_family_domain.csv",
              [dict(initial_family=f,domain=d,**summarize([r for r in rows if
               (r["initial_family"],r["domain"])==(f,d)])) for f,d in
               sorted({(r["initial_family"],r["domain"]) for r in rows})])
    print(json.dumps(summarize(rows)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dataset",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.dataset,args.output)

