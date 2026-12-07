"""Merge the frozen joint v2 data, the completed block, and its reviewed BCC frames."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shlex
import tempfile


SPLITS=("train","validation","test","external")
BASE_SHA="5cc0079e60554b962dc3471b2ce4bbd7e700b2513486106088e64abfbb975312"
REVIEW={
    "train":("beta_bcc_Ti30Al8Zr16","alpha_beta_30_8_16",{1,21,40,60}),
    "test":("beta_bcc_Ti40Al8Zr6","alpha_beta_40_8_6",{1,12,48,60}),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition,message):
    if not condition:
        raise ValueError(message)


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def xyz(path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8",newline="") as stream:
        for header in stream:
            count=int(header)
            comment=stream.readline()
            meta=dict(value.split("=",1) for value in shlex.split(comment))
            rows=[stream.readline() for _ in range(count)]
            check(count>0 and rows[-1].endswith(("\n","\r")),"Incomplete frame in "+str(path))
            yield meta,"".join([header,comment,*rows])


def checked_summary(folder,files_key):
    summary=json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    for file,digest in summary[files_key].items():
        check(sha(folder/file)==digest,"Checksum mismatch: "+str(folder/file))
    return summary


def assemble(baseline,gpu,review,target):
    v2=checked_summary(baseline,"file_sha256")
    increment=checked_summary(gpu,"files")
    exception=checked_summary(review,"files")
    check(v2["version"]=="joint-ternary-v2-force-aware" and sha(baseline/"manifest.csv")==BASE_SHA,
          "Unexpected frozen dataset")
    check(BASE_SHA==increment["frozen_manifest_sha256"]==exception["frozen_manifest_sha256"],
          "Source split provenance does not match")
    check(sha(gpu/"summary.json")==exception["parent_export_summary_sha256"] and exception["job"]==21050606,
          "Reviewed frames belong to a different export")
    with (baseline/"manifest.csv").open(newline="",encoding="utf-8-sig") as stream:
        original={r["config_id"]:r for r in csv.DictReader(stream) if r["decision"]=="kept"}
    check(len(original)==v2["n_kept"]==287,"Unexpected size of the frozen dataset")
    audit=json_lines(gpu/"membership.jsonl")
    gpu_index={(r["file"],r["geometry_sha256"]):r for r in audit if r["file"]}
    check(len(gpu_index)==sum(bool(r["file"]) for r in audit),"Duplicate emitted GPU frame")
    dropped={}
    for r in gpu_index.values():
        if r["decision"]=="add":
            check(not r["replaces"],"Invalid replacement on an addition")
            continue
        check(r["decision"]=="replace_force_only" and r["replaces"],"Invalid GPU membership decision")
        for key in r["replaces"]:
            old=original[key]
            check(key not in dropped and (old["split"],old["geometry_sha256"],old["parent_group"],old["split_group"])
                  ==(r["split"],r["geometry_sha256"],r["parent_group"],r["split_group"])
                  and old["use_energy"]==old["use_virial"]=="0","Invalid replacement of a frozen frame")
            dropped[key]=r
    extra=json_lines(review/"membership.jsonl")
    extra_index={(r["file"],r["geometry_sha256"]):r for r in extra}
    check(len(extra)==len(extra_index)==exception["verified_frames"]==8,"Review must contain eight distinct frames")
    for split,(source,group,steps) in REVIEW.items():
        subset=[r for r in extra if r["split"]==split]
        check(len(subset)==4 and {r["source_step"] for r in subset}==steps,"Unexpected reviewed steps")
        for r in subset:
            check(r["source_directory"]==source and r["parent_group"]==r["split_group"]==group
                  and r["electronic_converged"] is True and r["ionic_converged"] is False
                  and r["decision"]=="add" and r["file"]==split+".extxyz"
                  and not r["replaces"],"Modified review provenance")

    ids=set()
    geometries=set()
    groups={}
    parents={}
    membership=[]
    counts=Counter()
    added=Counter()
    replacements=Counter()
    full_labels=Counter()
    consumed_base=set()
    consumed_exports=set()
    check(not target.exists(),"Choose a fresh dataset directory")
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix=".joint-") as directory:
        stage=Path(directory)/"publish"
        stage.mkdir()
        for split in SPLITS:
            sources=[(baseline,split+".extxyz",None),
                     (gpu,"replace-"+split+".extxyz",gpu_index),
                     (gpu,split+".extxyz",gpu_index),
                     (review,split+".extxyz",extra_index)]
            with (stage/(split+".extxyz")).open(encoding="utf-8",mode="w",newline="") as output:
                for folder,name,index in sources:
                    for meta,text in xyz(folder/name):
                        config_id=meta["config_id"]
                        geom=meta["geometry_sha256"]
                        if index is None:
                            record=original[config_id]
                            check(config_id not in consumed_base,"Repeated baseline ID")
                            consumed_base.add(config_id)
                            if config_id in dropped:
                                continue
                            origin="frozen_v2"
                        else:
                            record=index[name,geom]
                            export_id=(folder,name,geom)
                            check(export_id not in consumed_exports,"Repeated export frame")
                            consumed_exports.add(export_id)
                            origin="reviewed_bcc" if index is extra_index else "gpu_21050606"
                            if record["decision"]=="replace_force_only":
                                replacements[split]+=1
                            else:
                                added[split]+=1
                        check((record["split"],record["geometry_sha256"],record["split_group"],record["parent_group"])
                              ==(split,geom,meta["split_group"],meta["parent_group"]),
                              "Changed split or provenance for "+config_id)
                        check(groups.setdefault(meta["split_group"],split)==split
                              and parents.setdefault(meta["parent_group"],split)==split,"Group leaks across splits")
                        check(config_id not in ids and geom not in geometries,"Duplicate geometry or config ID")
                        ids.add(config_id)
                        geometries.add(geom)
                        entry=dict(record,config_id=config_id,file=split+".extxyz",origin=origin,
                                   use_energy=int(meta["use_energy"]),use_virial=int(meta["use_virial"]))
                        if origin=="reviewed_bcc":
                            check(meta["ionic_converged"]=="false" and meta["electronic_converged"]=="true"
                                  and int(meta["source_step"])==record["source_step"]
                                  and meta["source_sha256"]==record["source_sha256"],
                                  "EXTXYZ review flags lost")
                        if entry["use_energy"] and entry["use_virial"]:
                            full_labels[split]+=1
                        membership.append(entry)
                        counts[split]+=1
                        output.write(text)
        check(consumed_base==set(original),"Frozen frames missing from input")
        check(len(consumed_exports)==len(gpu_index)+len(extra_index),"Missing EXTXYZ frames from export")
        check(sum(added.values())==59 and sum(replacements.values())==4,"Unexpected number of additions")
        check(sum(counts.values())==346,"Wrong final dataset count")
        with (stage/"membership.jsonl").open("w",encoding="utf-8",newline="\n") as stream:
            for r in membership:
                stream.write(json.dumps(r,sort_keys=True,allow_nan=False)+"\n")
        summary=dict(version="joint-ternary-v3-21050606-bcc-reviewed",frames=dict(counts),
                     full_energy_force_stress=dict(full_labels),frozen_v2_frames=len(original),
                     additions=dict(added),replacements=dict(replacements),reviewed_bcc=exception["counts"],
                     total_frames=sum(counts.values()),frozen_manifest_sha256=BASE_SHA,
                     gpu_summary_sha256=sha(gpu/"summary.json"),review_summary_sha256=sha(review/"summary.json"),
                     files={p.name:sha(p) for p in sorted(stage.iterdir())})
        (stage/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
        stage.rename(target)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("baseline","gpu","review","target"):
        parser.add_argument(name,type=Path)
    print(json.dumps(assemble(**vars(parser.parse_args())),indent=2))
