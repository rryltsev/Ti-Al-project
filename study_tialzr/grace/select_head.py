import gzip
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from ase.io import read
from backend import CHECKPOINT_HASHES, sha, save

def main():
    val={a.info["config_id"]:a for a in read("data/validation.extxyz",index=":")}
    train=json.loads(Path("training.json").read_text())
    candidates=dict(train["candidates"])
    exclusions={}
    encoder_path=Path("encoder-training.json")
    encoder_val=Path("predictions/encoder/validation.jsonl.gz")
    if encoder_path.is_file() and encoder_val.is_file():
        candidates["encoder"]=json.loads(encoder_path.read_text())
    else:
        exclusions["encoder"]="Training or complete validation output unavailable at scheduler termination"
    scores={}
    group_scores={}
    for model in ["pretrained",*candidates]:
        files=sorted((Path("predictions")/model).glob("validation*.jsonl.gz"))
        rows=[]
        for p in files:
            with gzip.open(p,"rt") as fp:
                rows.extend(json.loads(line) for line in fp)
        assert len(rows)==len(val) and {r["config_id"] for r in rows}==set(val),(model,len(rows),len(val))
        groups=defaultdict(list)
        for r in rows:
            a=val[r["config_id"]]
            if set(a.get_chemical_symbols())!={"Ti","Al","Zr"}:
                continue
            g=str(a.info.get("split_group",a.info.get("parent_group",r["config_id"])))
            groups[g].append(float(np.mean((np.asarray(r["forces"])-a.get_forces(apply_constraint=False))**2)))
        assert groups
        group_scores[model]={g:float(np.sqrt(np.mean(v))) for g,v in groups.items()}
        scores[model]=float(np.sqrt(np.mean([np.mean(v) for v in groups.values()])))
    selected=min(scores,key=scores.get)
    ft=min(candidates,key=scores.get)
    best={"method":"RMSE of direct ternary validation force components, equal mean over configurations in a parent group, equal mean squared errors over groups. Ties retain pretrained.",
          "validation_sha256":sha("data/validation.extxyz"),"scores":scores,"group_scores":group_scores,
          "selected":selected,"best_finetuned":ft,"excluded":exclusions,"pretrained_hashes":CHECKPOINT_HASHES,
          "best_finetuned_hashes":candidates[ft]["hashes"]}
    save("selection.json",best)

if __name__=="__main__":
    main()
