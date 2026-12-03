"""Apply the committed top-18 selection protocol using archived force predictions."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
JOINT = OUT.parents[1]
sys.path.insert(0, str(JOINT))
from score_holdout import references
from dpa4_air.run import geometry_only

STATES = ("pretrained", "finetuned")
K = 18
N = 87


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predictions(path, refs):
    result = {}
    for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        cid = row["config_id"]
        if cid in result or cid not in refs:
            raise ValueError(f"Unexpected ID in {path}: {cid}")
        f = np.asarray(row["forces_eV_A"])
        if f.shape != refs[cid][2].shape or not np.isfinite(f).all():
            raise ValueError(f"Invalid forces in {path}: {cid}")
        result[cid] = f
    if result.keys() != refs.keys():
        raise ValueError(f"Missing predictions in {path}")
    return result


def rank(rows, col):
    return sorted(rows, key=lambda x: (-rows[x][col], x))


def main():
    reference = JOINT / "data/test.extxyz"
    expected = "88be10f2aeb3cf81c592dfa1f36280e0ea9871c38255e80c8bc9a7ea12a3a7a4"
    assert sha(reference) == expected
    geometry_hash = hashlib.sha256(geometry_only(reference)).hexdigest()
    provenance = {"test_sha256": expected, "shared_test_geometry_sha256": geometry_hash, "models": {}}
    refs = references(reference)
    assert len(refs) == N and math.ceil(.2*N) == K
    rows = {key: dict(config_id=key, group=val[0]["split_group"], domain=val[0]["domain"],
                      source_protocol=val[0]["source_protocol"]) for key,val in refs.items()}
    jobs = {}
    for family in ("dpa4_air","dpa4c_air"):
        directory = JOINT / family / "collected"
        receipt = json.loads((directory/"receipt.json").read_bytes())
        submission = json.loads((directory.parent/"submission.json").read_bytes())
        assert str(receipt["job"]) == str(submission["job"])
        assert submission["sha256"]["data/test_geometry.extxyz"] == geometry_hash
        jobs[family] = (directory,receipt)
    for state in STATES:
        preds = {}
        for family,(directory,receipt) in jobs.items():
            name = f"results/{state}-test.jsonl"
            path = directory/name
            digest = sha(path)
            assert digest == receipt["files"][name]
            assertion = json.loads((directory/"results"/f"{state}-acceptance.json").read_bytes())
            assert assertion["passed"]
            preds[family] = predictions(path,refs)
            provenance["models"][f"{state}_{family}"] = {
                "job":receipt["job"],"frozen_model_sha256":assertion["model_sha256"],
                "predictions_sha256":digest}
        for key,(h,e,f,s,symbols) in refs.items():
            compact = preds["dpa4c_air"][key]
            for metric,delta in (("disagreement", preds["dpa4_air"][key]-compact),
                                 ("compact_error", compact-f)):
                site = np.linalg.norm(delta,axis=1)/np.sqrt(3.)
                idx = int(site.argmax())
                rows[key][f"{metric}_{state}"] = float(site[idx])
                rows[key][f"{metric}_{state}_atom0"] = idx
                rows[key][f"{metric}_{state}_element"] = str(symbols[idx])
    cases = []
    groups = {r["group"] for r in rows.values()}
    assert len(groups) == 24
    for score_state in STATES:
        selection = rank(rows, "disagreement_"+score_state)
        rank_score = {cid:i for i,cid in enumerate(selection,1)}
        picked = set(selection[:K])
        for key,r in rows.items():
            r["disagreement_rank_"+score_state] = rank_score[key]
        for truth_state in STATES:
            err_name = "compact_error_"+truth_state
            target_order = rank(rows,err_name)
            target = set(target_order[:K])
            missed = next(cid for cid in target_order if cid not in picked)
            for i,key in enumerate(target_order,1):
                rows[key]["compact_error_rank_"+truth_state] = i
            intersections = picked & target
            coverage = {}
            sets = {dom:{cid for cid,r in rows.items() if r["domain"]==dom}
                    for dom in sorted({r["domain"] for r in rows.values()})}
            sets["static_Dec_alpha_SQS"] = {cid for cid,r in rows.items() if r["domain"]=="sqs_mod"
                                            and r["source_protocol"]=="december"}
            assert len(sets["static_Dec_alpha_SQS"]) == 1
            for dom,members in sets.items():
                coverage[dom] = dict(frames=len(members),selected=len(members & picked),
                                     true_worst=len(members & target),found=len(members & intersections),
                                     groups=len({rows[c]["group"] for c in members}),
                                     selected_groups=len({rows[c]["group"] for c in members & picked}))
            worst = rows[missed]
            cases.append(dict(selector_state=score_state,truth_state=truth_state,hits=len(intersections),
                              recall=len(intersections)/K,unique_selected_groups=len({rows[c]["group"] for c in picked}),
                              unique_target_groups=len({rows[c]["group"] for c in target}),
                              selector_cutoff=rows[selection[K-1]]["disagreement_"+score_state],
                              truth_cutoff=rows[target_order[K-1]][err_name],
                              largest_miss=dict(config_id=missed,domain=worst["domain"],group=worst["group"],
                                                source_protocol=worst["source_protocol"],score_rank=rank_score[missed],
                                                truth_rank=target_order.index(missed)+1,error=worst[err_name],
                                                disagreement=worst["disagreement_"+score_state],
                                                worst_atom0=worst[err_name+"_atom0"],element=worst[err_name+"_element"]),
                              domains=coverage))
    with (OUT/"frames.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=next(iter(rows.values())).keys())
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    def top(field,state):
        return set(rank(rows,field+"_"+state)[:K])
    summary = dict(N=N,k=K,random_expected_hits=K*K/N,random_expected_recall=K/N,
                   pre_post_selected_overlap=len(top("disagreement",STATES[0]) & top("disagreement",STATES[1])),
                   pre_post_true_worst_overlap=len(top("compact_error",STATES[0]) & top("compact_error",STATES[1])),
                   cases=cases,provenance=provenance)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print([(r["selector_state"],r["truth_state"],r["hits"]) for r in cases])


if __name__ == "__main__":
    main()
