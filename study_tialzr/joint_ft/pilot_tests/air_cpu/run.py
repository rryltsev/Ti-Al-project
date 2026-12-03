"""Stage only missing Air pilot components and preserve completed CPU work on restart."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import shlex
import tarfile


LOCAL = Path(__file__).resolve().parent
PILOT = LOCAL.parent
SERIES = PILOT/"air_cpu_fallback"
JOINT = PILOT.parent
STUDY = JOINT.parent
spec = importlib.util.spec_from_file_location("gpu_package", PILOT/"air/run.py")
air = importlib.util.module_from_spec(spec)
spec.loader.exec_module(air)
from run import geometry_only

CANDIDATES = ("pretrained","finetuned")
COMPONENTS = ("acceptance","train","validation","test","legacy_test","properties","gamma")


def build(operations):
    raw = air.package("u2626")
    for key in ("worker.py","job.sbatch","properties.py"):
        raw.pop(key)
    raw.update({n:(LOCAL/n).read_bytes() for n in ("worker.py","job.sbatch","reuse_cpu.py")})
    raw["benchmark_common.py"] = (PILOT/"cair/benchmark.py").read_bytes()
    raw["evaluate_panel.py"] = (STUDY/"analysis/fm_pair_panel/dpa4c_run/evaluate_panel.py").read_bytes()
    for split in air.SIZES:
        name = f"data/{split}.extxyz"
        raw[name] = geometry_only(STUDY/name)
    plan = {c:[] for c in CANDIDATES}
    for op in operations:
        name, task = op.split(":",1)
        if name not in plan or task not in COMPONENTS or task in plan[name]:
            raise ValueError(op)
        if name == "pretrained" and task not in ("acceptance","gamma"):
            raise ValueError("Original Air panels and properties already completed on GPU")
        plan[name].append(task)
    raw["operations.json"] = (json.dumps(plan,indent=2)+"\n").encode()
    return raw


def resubmit(series):
    current = series/"submission.json"
    record = json.loads(current.read_bytes())
    old = record["job"]
    host = record["host"]
    status = air.ssh(host, f"sacct -nPX -j {old} -o JobIDRaw,State,ExitCode").decode()
    if not any(row.startswith((f"{old}|TIMEOUT|", f"{old}|NODE_FAIL|", f"{old}|PREEMPTED|")) for row in status.splitlines()):
        raise ValueError(f"Expected an interrupted attempt; reconcile state: {status}")
    entry = series/f"resume-after-{old}.json"
    with entry.open("x") as stream:
        json.dump(dict(previous=record,status=status),stream,indent=2)
    jid=air.ssh(host, f"cd {shlex.quote(record['remote'])} && sbatch --parsable job.sbatch").decode().strip().split(";")[0]
    if not jid.isdigit():
        raise RuntimeError("Uncertain resubmission, check Slurm before retry")
    current.write_text(json.dumps(dict(record,job=jid,previous_job=old),indent=2))
    print(jid)


def collect(series, graph=False):
    record=json.loads((series/"submission.json").read_bytes())
    host, jid, remote=record["host"], record["job"], record["remote"]
    status=air.ssh(host,f"sacct -nPX -j {jid} -o JobIDRaw,State,ExitCode").decode().splitlines()
    if f"{jid}|COMPLETED|0:0" not in status:
        raise ValueError(status)
    work=shlex.quote(remote+"/persist")
    manifest=air.ssh(host,f"cd {work} && test -s completed.txt && sha256sum --quiet -c results.sha256 && cat results.sha256")
    hashes={name:h for h,name in (line.split(None,1) for line in manifest.decode().splitlines())}
    if any(Path(n).name!=n for n in hashes):
        raise ValueError("Nonflat results")
    plan=json.loads(air.ssh(host, f"cat {shlex.quote(remote+'/operations.json')}"))
    required={"hardware.txt"}
    for name, ops in plan.items():
        if not ops:
            continue
        model_file=name+("-graph.pt2" if graph else ".pt2")
        required.update([model_file, name+"-native.json",name+"-warmup.json"])
        for op in ops:
            if op=="acceptance":
                continue
            suffix=".jsonl" if op in air.SIZES else ".json"
            required.add(f"{name}-{op}"+suffix)
            if op=="gamma":
                required.add(f"{name}-gamma-initial.json")
    if set(hashes)!=required:
        raise ValueError(f"Missing or unexpected files: {set(hashes)^required}")
    dest=series/"collected"
    dest.mkdir(exist_ok=True)
    names=" ".join(shlex.quote(n) for n in sorted(required))
    blob=air.ssh(host,f"cd {work} && tar czf - {names}")
    with tarfile.open(fileobj=io.BytesIO(blob),mode="r:gz") as tar:
        for member in tar:
            raw=tar.extractfile(member).read()
            if air.checksum(raw)!=hashes[member.name]:
                raise ValueError(member.name)
            (dest/member.name).write_bytes(raw)
    for name,ops in plan.items():
        if ops:
            accepted=json.loads((dest/f"{name}-warmup.json").read_bytes())
            model_file=name+("-graph.pt2" if graph else ".pt2")
            if not accepted["passed"] or accepted["model_sha256"]!=hashes[model_file]:
                raise ValueError(name)
    (dest/"receipt.json").write_text(json.dumps(dict(job=jid,slurm=status,files=hashes,operations=plan,
                                                    remote=remote+"/persist"),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="mode",required=True)
    for key in ("inspect","submit"):
        q=sub.add_parser(key)
        q.add_argument("operations",nargs="+",help="candidate:split, candidate:properties or candidate:gamma")
        q.add_argument("--reuse-accepted",action="store_true",
                       help="Use exports that passed CPU and GPU acceptance under a separate pilot receipt")
        q.add_argument("--graph",action="store_true",help="Convert original .pt via the documented graph AOT exporter")
        q.add_argument("--cascade",action="store_true",help="Check the finetuned graph on the a2019 CPU class")
        if key=="submit":
            q.add_argument("--account",choices=("u2626",),required=True)
            q.add_argument("--host",required=True)
            q.add_argument("--remote",required=True)
    for key in ("resume","collect"):
        q=sub.add_parser(key)
        q.add_argument("--reuse-accepted",action="store_true")
        q.add_argument("--graph",action="store_true")
        q.add_argument("--cascade",action="store_true")
    args=p.parse_args()
    if args.graph and args.reuse_accepted:
        raise ValueError("Graph series uses its own separately accepted artifacts")
    if args.cascade and not args.graph:
        raise ValueError("Cascade Lake check requires the graph exporter")
    series=SERIES/"graph" if args.graph else (SERIES/"pilot" if args.reuse_accepted else SERIES)
    if args.cascade:
        series=SERIES/"cascade"
    if args.mode=="collect":
        collect(series,graph=args.graph)
    elif args.mode=="resume":
        resubmit(series)
    else:
        raw=build(args.operations)
        if args.graph:
            raw["job.sbatch"]=(LOCAL/"graph.sbatch").read_bytes()
            for name in ("graph_check.py","graph_stage.sh"):
                raw[name]=(LOCAL/name).read_bytes()
            if args.cascade:
                if args.operations != ["finetuned:acceptance"]:
                    raise ValueError("Only the finetuned acceptance is enabled for Cascade Lake")
                raw["graph.sbatch"]=raw["job.sbatch"]
                raw["job.sbatch"]=(LOCAL/"cascade.sbatch").read_bytes()
        if args.reuse_accepted:
            upstream=json.loads((SERIES/"submission.json").read_bytes())
            raw["reuse.json"]=(json.dumps(dict(path=upstream["remote"]+"/persist",job=upstream["job"]))+"\n").encode()
        if args.mode=="submit":
            series.mkdir(exist_ok=True)
            air.dispatch(args,series,raw)
        else:
            print(raw["operations.json"].decode(),len(raw),"files")
