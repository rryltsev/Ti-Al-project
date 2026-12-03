"""Reserve complete host families before fitting; limit the influence of any one relaxation."""
import csv
import gzip
import hashlib
import json
import shlex
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = root / "data"
alias = {"Al":"fcc_Al", "Al2Ti":"C11b_Al2Ti", "Al3Ti":"D022_Al3Ti"}
heldout = {"beta_Ti":"test", "C11b_Al2Ti":"test", "gamma_TiAl":"validation"}
cap=4
parents=defaultdict(list)
with gzip.open(data/"stage_all.extxyz.gz","rt",encoding="utf-8") as f:
    while (line:=f.readline()):
        n=int(line)
        hdr=f.readline()
        m=dict(item.split("=",1) for item in shlex.split(hdr))
        body=[f.readline() for _ in range(n)]
        assert all(len(row.split())==7 for row in body)
        species=Counter(row.split()[0] for row in body)
        assert species.keys() <= {"Ti","Al","Zr"}
        row=dict(id=m["config_id"], parent=m["source_directory"], group=alias.get(m["topology"],m["topology"]),
                 domain=m["domain"], stage=m["source_stage"], file=m["source_relative"], step=int(m["source_step_1based"]),
                 geom=m["geometry_sha256"], source_sha256=m["source_sha256"], nTi=species["Ti"], nAl=species["Al"],
                 nZr=species["Zr"], content=line+hdr+"".join(body))
        parents[row["parent"]].append(row)

membership=[]
ids=set()
labels=defaultdict(Counter)
with (data/"train.extxyz").open("w",encoding="utf-8",newline="\n") as train, (data/"validation.extxyz").open("w",encoding="utf-8",newline="\n") as valid, (data/"test.extxyz").open("w",encoding="utf-8",newline="\n") as test:
    streams={"train":train,"validation":valid,"test":test}
    for parent,frames in sorted(parents.items()):
        frames.sort(key=lambda r:(r["stage"]!="singlepoint",r["file"],r["step"]))
        size=min(len(frames),cap)
        selected={0} if size==1 else {round(i*(len(frames)-1)/(size-1)) for i in range(size)}
        for i,r in enumerate(frames):
            content=r.pop("content")
            assert r["geom"] not in ids
            ids.add(r["geom"])
            s=heldout.get(r["group"],"train")
            r.update(split=s,selected=int(i in selected))
            if i in selected:
                streams[s].write(content)
                labels[s]["frames"]+=1
                labels[s]["ternary"]+=int(all(r[k] for k in ("nZr","nTi","nAl")))
            membership.append(r)

assert len(ids)==1771 and len(parents)==208
for s in labels:
    rr=[r for r in membership if r["split"]==s]
    labels[s]["parents"]=len({r["parent"] for r in rr})
    labels[s]["ternary_parents"]=len({r["parent"] for r in rr if r["nZr"]})
    labels[s]["all_available"]=len(rr)
    labels[s]["all_ternary"]=sum(r["nZr"]>0 for r in rr)
    labels[s]["sha256"]=hashlib.sha256((data/(s+".extxyz")).read_bytes()).hexdigest()
with (data/"membership.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(membership[0]))
    w.writeheader();w.writerows(membership)
out={"host_family_holdout":heldout,"train_remaining_families":True,"max_frames_per_directory":cap,
     "selection":"first single point where available, then evenly spaced indices over archived relaxation steps",
     "all_stage_sha256":hashlib.sha256((data/"stage_all.extxyz.gz").read_bytes()).hexdigest(),"splits":labels}
(data/"split.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
print(json.dumps(labels,indent=2))
