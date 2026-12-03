"""Check the published ASE files, group boundaries, and external fingerprints; bundle the data."""
import csv
import gzip
import hashlib
import json
import shlex
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
data=root/"data"
out=root/"Ti-Al-Zr-dataset.zip"
atomic_number={"Ti":22,"Al":13,"Zr":40}

def walk(path):
    with (gzip.open(path,"rt",encoding="utf-8") if path.suffix==".gz" else path.open(encoding="utf-8")) as f:
        while (line:=f.readline()):
            n=int(line); meta=dict(field.split("=",1) for field in shlex.split(f.readline()))
            rows=[f.readline().split() for _ in range(n)]
            assert all(r[0] in atomic_number and len(r)==7 for r in rows)
            xyzf=np.array([r[1:] for r in rows],float)
            cell=np.fromstring(meta["Lattice"],sep=" ").reshape(3,3)
            stress=np.fromstring(meta["stress"],sep=" ")
            assert np.isfinite(xyzf).all() and np.isfinite(stress).all() and stress.size in (6,9)
            assert np.isfinite(float(meta["energy"])) and np.linalg.det(cell)>0 and meta["pbc"]=="T T T"
            site=np.linalg.solve(cell.T,xyzf[:,:3].T).T
            coords=np.rint(site*1e7).astype("<i8")%10000000
            sites=np.column_stack(([atomic_number[r[0]] for r in rows], coords))
            geo=hashlib.sha256(np.rint(cell*1e7).astype("<i8").tobytes()+sites[np.lexsort(sites[:,::-1].T)].astype("<i8").tobytes()).hexdigest()
            yield meta["config_id"],geo

membership=list(csv.DictReader((data/"membership.csv").open(encoding="utf8")))
index={x["id"]:x for x in membership}
seen=set(); groups=set(); parents=set()
stats={}
for split in ("train","validation","test"):
    recs=list(walk(data/(split+".extxyz")))
    assert len(recs)==len(set(recs))
    assert all(index[k]["split"]==split and index[k]["selected"]=="1" for k,_ in recs)
    gg={index[id_]["group"] for id_,_ in recs}; pp={index[id_]["parent"] for id_,_ in recs}
    hh={h for _,h in recs}
    assert not gg&groups and not pp&parents and not hh&seen
    groups|=gg; parents|=pp; seen|=hh
    stats[split]={"n":len(recs),"parent_count":len(pp),"host_groups":sorted(gg)}
source=list(walk(data/"stage_all.extxyz.gz"))
assert len(source)==len(set(k for k,_ in source))==len(set(h for _,h in source))==1771
legacy=list(walk(data/"legacy_test.extxyz"))
assert len(legacy)==49 and len(set(h for _,h in legacy))==49
assert not ({h for _,h in legacy} & {h for _,h in source})
stats["legacy_test"]={"count":len(legacy),"matching_stage_fingerprints":0,
                      "comparison":"species, periodic fractional coordinates and cell quantized to 1e-7; no symmetry standardization"}
names=["README.txt","stage_all.extxyz.gz","train.extxyz","validation.extxyz","test.extxyz","legacy_test.extxyz",
       "membership.csv","split.json","legacy_test_manifest.csv","legacy_test_protocol.json"]
stats["sha256"]={name:hashlib.sha256((data/name).read_bytes()).hexdigest() for name in names}
(data/"checks.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf-8")
with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for name in names+["checks.json"]:
        z.write(data/name,name,compress_type=zipfile.ZIP_STORED if name.endswith(".gz") else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in stats["sha256"].items())
print(out,len(source),len(seen),len(legacy),out.stat().st_size)
