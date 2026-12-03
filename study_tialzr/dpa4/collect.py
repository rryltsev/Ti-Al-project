"""Copy immutable comparison/benchmark evidence and verify job states, digests and IDs."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shlex
import tarfile

from cluster import LOCAL,REMOTE,STUDY,ssh


def collect(kind):
    receipt=json.loads((LOCAL/("submission.json" if kind=="comparison" else kind+"-submission.json")).read_text())
    jid=receipt["job_id"]
    assert jid.isdigit()
    base=receipt["target"]+f"/execution-{jid}"
    state=ssh(f"sacct -X -j {jid} -nP -o State,ExitCode").decode().strip()
    if state!="COMPLETED|0:0":
        raise RuntimeError(f"Expected completed numeric output of {jid}: {state}")
    if kind=="comparison":
        files=["comparison.complete","training_summary.json","input.json","hardware.txt","stages.log","lcurve.out","train.log",
               "freeze.log","adapted.pt","adapted.pt2","checkpoints/model.ckpt-1000.pt","results/selection.json"]
        for model in ("pretrained","finetuned"):
            files.extend(["results/"+model+"-"+f for f in ("acceptance.json","reference.json","train.jsonl",
                                                            "validation.jsonl","test.jsonl")])
    elif kind=="properties":
        files=["properties.complete"]+[p+"-"+r for p in ("pretrained","finetuned") for r in ("properties.json","legacy_test.jsonl")]
    else:
        files=["gamma.complete","pretrained-gamma.json","finetuned-gamma.json"]
    listed=" ".join(shlex.quote(n) for n in files)
    raw=ssh(f"cd {base} && sha256sum {listed}").decode().splitlines()
    sums={line.split(None,1)[1]:line.split(None,1)[0] for line in raw}
    assert set(sums)==set(files)
    package=ssh(f"cd {base} && tar czf - {listed}")
    target=LOCAL/"collected"/jid
    with tarfile.open(fileobj=io.BytesIO(package),mode="r:gz") as arc:
        assert set(arc.getnames())==set(files)
        for member in arc.getmembers():
            name=member.name
            assert member.isfile() and not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts
            blob=arc.extractfile(member).read()
            assert hashlib.sha256(blob).hexdigest()==sums[name]
            path=target/name
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists() and path.read_bytes()!=blob:
                raise RuntimeError("Previously collected contents changed: "+name)
            path.write_bytes(blob)
    if kind=="comparison":
        metrics=json.loads((target/"results/selection.json").read_text())
        for model in ("pretrained","finetuned"):
            acceptance=json.loads((target/"results"/(model+"-acceptance.json")).read_text())
            assert acceptance["passed"] and acceptance["model_sha256"]==metrics["candidate_sha256"][model]
            if model=="finetuned":
                assert sums["adapted.pt2"]==acceptance["model_sha256"] and sums["adapted.pt"]==acceptance["source_sha256"]
            for split,n in (("train",332),("validation",91),("test",91)):
                pred=[json.loads(line)["config_id"] for line in (target/"results"/(model+"-"+split+".jsonl")).read_text().splitlines()]
                assert len(pred)==len(set(pred))==n
    elif kind=="properties":
        refs=json.loads((STUDY/"references/benchmark.json").read_text(encoding="utf-8-sig"))
        for model in ("pretrained","finetuned"):
            pred=[json.loads(line)["config_id"] for line in (target/(model+"-legacy_test.jsonl")).read_text().splitlines()]
            assert len(pred)==len(set(pred))==49
            ids=[p["id"] for p in json.loads((target/(model+"-properties.json")).read_text())["phases"]]
            assert set(ids)=={p["id"] for p in refs["phases"]} and len(set(ids))==len(ids)
    else:
        spec=json.loads((STUDY/"gamma_lattice/spec.json").read_text())
        for model in ("pretrained","finetuned"):
            ids=[row["id"] for row in json.loads((target/(model+"-gamma.json")).read_text())["cases"]]
            assert len(ids)==len(set(ids))==6 and set(ids)=={x["id"] for x in spec["cases"]}
    (target/"receipt.json").write_text(json.dumps({"job":jid,"state":state,"root":base,"file_sha256":sums},indent=2)+"\n")
    print(target)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=["comparison","properties","gamma"])
    collect(p.parse_args().kind)
