"""Stage, collect, and verify the pilot benchmarks for the two locked DPA4-Air checkpoints."""
import argparse
import io
import json
from pathlib import Path
import shlex
import sys
import tarfile


LOCAL = Path(__file__).resolve().parent
JOINT = LOCAL.parents[1]
STUDY = JOINT.parent
sys.path.insert(0, str(JOINT/"dpa4_air"))
from run import checksum, dispatch, ssh


CANDIDATES = ("pretrained", "finetuned")
SIZES = {"train": 332, "validation": 91, "test": 91, "legacy_test": 49}


def pilot_files():
    files = {name: LOCAL/name for name in ("worker.py", "job.sbatch")}
    files.update({"evaluate.py": STUDY/"dpa4/evaluate.py", "properties.py": STUDY/"dpa4/properties.py",
                  "run_properties.py": STUDY/"properties/run_properties.py",
                  "run_gamma.py": STUDY/"gamma_lattice/run_gamma.py",
                  "gamma_continuation.py": LOCAL.parent/"gamma_continuation.py",
                  "gamma/spec.json": STUDY/"gamma_lattice/spec.json",
                  "gamma/inputs.extxyz": STUDY/"gamma_lattice/inputs.extxyz",
                  "references/benchmark.json": STUDY/"references/benchmark.json",
                  "acceptance-probes.extxyz": JOINT/"data/train.extxyz"})
    hashes = json.loads((STUDY/"data/checks.json").read_text())["sha256"]
    for split in SIZES:
        name = split+".extxyz"
        path = STUDY/"data"/name
        if checksum(path.read_bytes()) != hashes[name]:
            raise ValueError("Changed pilot split: "+split)
        files["data/"+name] = path
    benchmark = json.loads(files["references/benchmark.json"].read_text(encoding="utf-8-sig"))
    if len(benchmark["phases"]) != 17:
        raise ValueError("Unexpected phase count")
    for phase in benchmark["phases"]:
        rel = Path(phase["structure_file"])
        if rel.parent != Path("structures"):
            raise ValueError(rel)
        path = STUDY/"references"/rel
        if checksum(path.read_bytes()) != phase["structure_sha256"]:
            raise ValueError("Changed phase: "+phase["id"])
        files["references/"+rel.as_posix()] = path
    gamma = json.loads(files["gamma/spec.json"].read_text())
    if len(gamma["cases"]) != 6 or checksum(files["gamma/inputs.extxyz"].read_bytes()) != gamma["input_sha256"]:
        raise ValueError("Invalid gamma inputs")
    return files


def package(account):
    files = pilot_files()
    exports = JOINT/"dpa4_air/collected"
    for candidate in CANDIDATES:
        for kind in ("reference", "acceptance"):
            name = f"{candidate}-{kind}.json"
            files["accepted/"+name] = exports/"results"/name
        acceptance = json.loads(files[f"accepted/{candidate}-acceptance.json"].read_text())
        frozen = exports/("pretrained.pt2" if candidate == "pretrained" else "adapted.pt2")
        if not acceptance["passed"] or checksum(frozen.read_bytes()) != acceptance["model_sha256"]:
            raise ValueError("Invalid frozen checkpoint")
        if account != "u2626":
            files[f"models/{candidate}.pt2"] = frozen
    return {name: path.read_bytes() for name, path in files.items()}


def ids(path):
    result = set()
    with path.open(encoding="utf8") as stream:
        for line in stream:
            count = int(line)
            header = dict(x.split("=", 1) for x in shlex.split(next(stream)) if "=" in x)
            cid = header["config_id"]
            if cid in result:
                raise ValueError(cid)
            result.add(cid)
            for _ in range(count):
                next(stream)
    return result


def verify(out, acceptance_paths=None, family="DPA4-Air"):
    if acceptance_paths is None:
        acceptance_paths = {c: JOINT/f"dpa4_air/collected/results/{c}-acceptance.json" for c in CANDIDATES}
    phase_spec = STUDY/"references/benchmark.json"
    gamma_spec = STUDY/"gamma_lattice/spec.json"
    phase_ids = [p["id"] for p in json.loads(phase_spec.read_text())["phases"]]
    gamma_ids = [p["id"] for p in json.loads(gamma_spec.read_text())["cases"]]
    expected = {s: ids(STUDY/f"data/{s}.extxyz") for s in SIZES}
    summary = {}
    for candidate, acceptance_path in acceptance_paths.items():
        warmup = json.loads((out/f"{candidate}-warmup.json").read_text())
        if not warmup["passed"]:
            raise ValueError(candidate+" warmup failed")
        for split, reference in expected.items():
            lines = (out/f"{candidate}-{split}.jsonl").read_text().splitlines()
            predicted = {json.loads(line)["config_id"] for line in lines}
            if predicted != reference or len(lines) != SIZES[split]:
                raise ValueError((candidate, split))
        properties = json.loads((out/f"{candidate}-properties.json").read_text())
        gamma = json.loads((out/f"{candidate}-gamma.json").read_text())
        accepted = json.loads(acceptance_path.read_text())
        if warmup["model_sha256"] != accepted["model_sha256"]:
            raise ValueError("Warmup hash and accepted model differ")
        if properties["model_sha256"] != warmup["model_sha256"] or gamma["model_id"] != family+"/"+warmup["model_sha256"]:
            raise ValueError("Wrong physical-property checkpoint")
        signatures = ((properties["reference_sha256"], phase_spec), (gamma["spec_sha256"], gamma_spec),
                      (properties["driver_sha256"], STUDY/"properties/run_properties.py"),
                      (gamma["driver_sha256"], STUDY/"gamma_lattice/run_gamma.py"))
        if any(actual != checksum(path.read_bytes()) for actual,path in signatures):
            raise ValueError("Pilot reference or driver hash mismatch")
        if [p["id"] for p in properties["phases"]] != phase_ids or [p["id"] for p in gamma["cases"]] != gamma_ids:
            raise ValueError("Incomplete property panel")
        summary[candidate] = dict(
            model_sha256=warmup["model_sha256"], splits=SIZES, phases=len(phase_ids),
            phase_errors=properties["errors"],
            relaxed=sum(bool(p.get("relax_converged")) for p in properties["phases"]),
            tensors=sum("Cij_GPa" in p.get("elastic", {}) for p in properties["phases"]),
            gamma_converged=sum(bool(p["converged"]) for p in gamma["cases"]))
    return summary


def collect(local=LOCAL, verifier=verify):
    submission = json.loads((local/"submission.json").read_text())
    host, jid = submission["host"], submission["job"]
    remote = shlex.quote(submission["remote"]+"/job-"+jid)
    status = ssh(host, f"sacct -nPX -j {jid} -o JobIDRaw,State,ExitCode,Elapsed").decode().strip()
    if not status.startswith(jid+"|COMPLETED|0:0|"):
        raise RuntimeError(status)
    manifest = ssh(host, f"cd {remote} && cat results.sha256").decode().splitlines()
    hashes = {name: dig for dig, name in (line.split(None, 1) for line in manifest)}
    if any(Path(name).name != name for name in hashes):
        raise ValueError("Unexpected remote result path")
    names = " ".join(shlex.quote(name) for name in hashes)
    blob = ssh(host, f"cd {remote} && tar czf - {names}")
    out = local/"collected"
    out.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
        if set(archive.getnames()) != set(hashes):
            raise ValueError("Incomplete result archive")
        for entry in archive:
            raw = archive.extractfile(entry).read()
            if checksum(raw) != hashes[entry.name]:
                raise ValueError(entry.name)
            (out/entry.name).write_bytes(raw)
    coverage = verifier(out)
    (out/"receipt.json").write_text(json.dumps(dict(job=jid, slurm=status, workdir=remote, files=hashes,
                                                   coverage=coverage), indent=2)+"\n")
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("check", "submit", "collect"))
    p.add_argument("--account", choices=("u2626", "u3129"))
    p.add_argument("--host")
    p.add_argument("--remote")
    p.add_argument("--recover", help="Reuse verified completed components from an archived failed job")
    p.add_argument("--after-diagnostics", action="store_true", help="Require successful allocated-node CUDA diagnostics")
    a = p.parse_args()
    if a.action == "collect":
        collect()
    else:
        if not a.account:
            p.error("Select the run owner explicitly")
        payload = package(a.account)
        if a.recover:
            if not a.recover.isdigit():
                p.error("Invalid previous job ID")
            old = LOCAL/"attempts"/a.recover
            record = json.loads((old/"recovery.json").read_text())
            if record["job"] != a.recover:
                raise ValueError("Wrong recovery record")
            for name in record["reusable"]:
                if name not in {f"pretrained-{s}.jsonl" for s in SIZES} | {"pretrained-properties.json"}:
                    raise ValueError(name)
                raw = (old/name).read_bytes()
                if checksum(raw) != record["files"][f"job-{a.recover}/{name}"]:
                    raise ValueError("Recovery checksum differs: "+name)
                payload["reuse/"+name] = raw
            payload["recovery.json"] = (old/"recovery.json").read_bytes()
        if a.after_diagnostics:
            diag = json.loads((LOCAL/"diagnostics/submission.json").read_text())
            if diag["account"] != a.account or not diag["job"].isdigit():
                raise ValueError("Invalid diagnostic predecessor")
            jid = diag["job"]
            payload["job.sbatch"] = payload["job.sbatch"].replace(
                b"#!/bin/bash", f"#!/bin/bash\n#SBATCH --dependency=afterok:{jid}\n#SBATCH --kill-on-invalid-dep=yes".encode(), 1)
            payload["diagnostic-output.txt"] = f"{diag['remote']}/slurm-{jid}.out\n".encode()
        if a.action == "submit":
            if not a.host or not a.remote:
                p.error("Missing host or remote")
            dispatch(a, LOCAL, payload)
        else:
            print(len(payload), "files,", sum(map(len, payload.values())), "bytes")
