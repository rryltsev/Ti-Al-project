"""Stage the frozen inputs once, or retrieve the complete historical test suite."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import shlex
import tarfile


LOCAL = Path(__file__).resolve().parent
JOINT = LOCAL.parents[1]
STUDY = JOINT.parent
spec = importlib.util.spec_from_file_location("cair_training_run", JOINT / "dpa4c_air/run.py")
cair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cair)
shared = cair.shared
STATES = ("pretrained", "finetuned")
SPLITS = ("train", "validation", "test", "legacy_test")


def stage(args):
    variables = {}
    for key, var in (("activate","ACTIVATE"), ("environment","ENV"), ("gcc","GCC")):
        val = getattr(args, key) or (cair.VERIFIED_U2626[key] if args.account == "u2626" else None)
        if not val or not val.startswith("/"):
            raise ValueError(f"Supply an absolute path for {key} for the chosen account")
        variables[var] = val
    raw = {"runtime.sh": "".join(f"{k}={shlex.quote(v)}\n" for k,v in variables.items()).encode()}
    for name in ("benchmark.py", "job.sbatch"):
        raw[name] = (LOCAL / name).read_bytes()
    raw["gamma_continuation.py"] = (LOCAL.parent/"gamma_continuation.py").read_bytes()
    for name, source in (("evaluate_panel.py", "analysis/fm_pair_panel/dpa4c_run/evaluate_panel.py"),
                         ("run_properties.py", "properties/run_properties.py"),
                         ("run_gamma.py", "gamma_lattice/run_gamma.py"),
                         ("references/benchmark.json", "references/benchmark.json"),
                         ("gamma/spec.json", "gamma_lattice/spec.json")):
        raw[name] = (STUDY/source).read_bytes()
    frozen = json.loads((STUDY/"data/checks.json").read_bytes())["sha256"]
    file_meta = {}
    for split in SPLITS:
        path = STUDY / "data" / f"{split}.extxyz"
        sha = shared.checksum(path.read_bytes())
        if sha != frozen[path.name]:
            raise ValueError(f"Pilot split digest mismatch: {split}")
        key = f"data/{split}.extxyz"
        raw[key] = shared.geometry_only(path)
        file_meta[split] = dict(reference_sha256=sha, geometry_sha256=shared.checksum(raw[key]))
    raw["pilot_split_sha256.json"] = (json.dumps(file_meta, indent=2)+"\n").encode()
    phases = json.loads(raw["references/benchmark.json"])["phases"]
    for phase in phases:
        rel = "references/" + phase["structure_file"]
        raw[rel] = (STUDY/rel).read_bytes()
        if shared.checksum(raw[rel]) != phase["structure_sha256"]:
            raise ValueError(rel)
    gamma = json.loads(raw["gamma/spec.json"])
    gamma_file = gamma["input_file"]
    raw["gamma/"+gamma_file] = (STUDY/"gamma_lattice"/gamma_file).read_bytes()
    if shared.checksum(raw["gamma/"+gamma_file]) != gamma["input_sha256"]:
        raise ValueError(gamma_file)
    collected = JOINT / "dpa4c_air/collected"
    for name, filename in zip(STATES, ("pretrained.pt2","adapted.pt2"), strict=True):
        acceptance = (collected/"results"/f"{name}-acceptance.json").read_bytes()
        evidence = json.loads(acceptance)
        raw[f"models/{name}-acceptance.json"] = acceptance
        blob = (collected/filename).read_bytes()
        if not evidence["passed"] or shared.checksum(blob) != evidence["model_sha256"]:
            raise ValueError(filename)
        raw[f"models/{name}.pt2"] = blob
    return raw


def collect():
    receipt = json.loads((LOCAL/"submission.json").read_bytes())
    jid = receipt["job"]
    work = receipt["remote"]+"/job-"+jid
    host = receipt["host"]
    status = shared.ssh(host, f"sacct -nPX -j {jid} -o JobIDRaw,State,ExitCode").decode().splitlines()
    if f"{jid}|COMPLETED|0:0" not in status:
        raise RuntimeError(f"Run not successfully completed: {status}")
    expected = {"hardware.txt"}
    for name in STATES:
        expected.update(f"{name}-{s}.jsonl" for s in SPLITS)
        expected.update(f"{name}-{s}.json" for s in ("properties","gamma","gamma-initial","receipt"))
        expected.add(f"{name}.log")
    output_files = sorted(expected | {"results.sha256","completed.txt"})
    command = f"cd {shlex.quote(work)} && test -s completed.txt && sha256sum -c --quiet results.sha256 && tar czf - " + " ".join(output_files)
    archive = shared.ssh(host, command)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as handle:
        if set(handle.getnames()) != set(output_files) or len(handle.getmembers()) != len(output_files):
            raise ValueError("Unexpected archive contents")
        bodies = {n:handle.extractfile(n).read() for n in output_files}
    digests = {n:h for h,n in (line.split(None,1) for line in bodies["results.sha256"].decode().splitlines())}
    if set(digests) != expected or any(shared.checksum(bodies[n]) != h for n,h in digests.items()):
        raise ValueError("Collected file digest mismatch")
    out = LOCAL/"collected"
    out.mkdir(exist_ok=True)
    for name, body in bodies.items():
        target = out/name
        target.with_suffix(".tmp").write_bytes(body)
        target.with_suffix(".tmp").replace(target)
    (out/"receipt.json").write_text(json.dumps(dict(job=jid, workdir=work, slurm=status, files=digests), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("inspect","submit"):
        p = sub.add_parser(mode)
        p.add_argument("account", choices=("u2626","u3129"))
        if mode == "submit":
            p.add_argument("host")
            p.add_argument("remote")
        for key in ("activate","environment","gcc"):
            p.add_argument("--"+key)
    sub.add_parser("collect")
    args = parser.parse_args()
    if args.mode == "collect":
        collect()
    elif args.mode == "submit":
        shared.dispatch(args, LOCAL, stage(args))
    else:
        payload = stage(args)
        print(json.dumps({k:shared.checksum(v) for k,v in payload.items()}, indent=2))
