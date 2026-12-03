"""Retrieve the raw single-node acceptance diagnostics for a terminal Cascade Lake attempt."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np


LOCAL = Path(__file__).resolve().parent
SERIES = LOCAL.parent / "air_cpu_fallback/cascade"
JOINT = LOCAL.parents[1]
sys.path.insert(0, str(JOINT / "dpa4_air"))
from run import ssh


def main():
    submit = json.loads((SERIES / "submission.json").read_bytes())
    job, remote, host = (submit[key] for key in ("job", "remote", "host"))
    status = ssh(host, f"sacct -nPX -j {job} -o JobIDRaw,State,Elapsed,ExitCode,NodeList").decode().strip()
    if status.split("|")[1] not in {"COMPLETED", "FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY"}:
        raise RuntimeError(f"Check scheduler before collection: {status}")
    out = SERIES / "attempts" / job
    out.mkdir(exist_ok=True, parents=True)
    names = [f"slurm-{job}.out", "persist/hardware.txt", f"persist/finetuned-{job}.log",
             f"persist/finetuned-convert-{job}.log", "persist/finetuned-native.json",
             "persist/finetuned-graph.pt2", "persist/finetuned-warmup.json"]
    remote_base = "cd " + shlex.quote(remote) + " && "
    hashes = ssh(host, remote_base + "for f in " + " ".join(map(shlex.quote, names)) +
                 '; do if test -f "$f"; then sha256sum "$f"; fi; done').decode()
    products = {}
    for line in hashes.splitlines():
        digest, name = line.split(None, 1)
        if name not in names or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(line)
        products[name] = digest
        if name.endswith(".pt2"):
            continue
        blob = ssh(host, remote_base + "cat " + shlex.quote(name))
        if hashlib.sha256(blob).hexdigest() != digest:
            raise RuntimeError(f"Retrieval changed {name}")
        (out / Path(name).name).write_bytes(blob)
    result = dict(job=job, slurm=status, remote=remote, files=products)
    log = out / f"finetuned-{job}.log"
    if log.exists():
        lines = log.read_text(encoding="utf8", errors="replace").splitlines()
        forwards = [line for line in lines if line.startswith("forward ")]
        result["last_forward_started"] = forwards[-1] if forwards else None
        result["completed_graph_comparisons"] = sum(line.startswith("residual ") for line in lines)
        result["signal_messages"] = [line for line in lines if "segmentation fault" in line.lower()]
    native_path = out / "finetuned-native.json"
    if native_path.exists():
        native = json.loads(native_path.read_bytes())
        gpu = json.loads((JOINT / "dpa4_air/collected/results/finetuned-reference.json").read_bytes())
        assert native["source_sha256"] == gpu["sha256"]
        errors = []
        for row, reference in zip(native["rows"][:len(gpu["rows"])], gpu["rows"], strict=True):
            assert row["id"] == reference["id"]
            errors.append([abs(row["e"] - reference["e"]) / row["n"],
                           np.max(np.abs(np.array(row["f"]) - reference["f"])),
                           np.max(np.abs(np.array(row["s"]) - reference["s"]))])
        result["native_cpu_vs_a100_maxima"] = dict(zip(
            ["energy_eV_per_atom", "force_max_eV_per_A", "stress_max_eV_per_A3"], np.max(errors, axis=0)))
    warmup = out / "finetuned-warmup.json"
    result["passed"] = warmup.exists() and json.loads(warmup.read_bytes())["passed"] and status.split("|")[1] == "COMPLETED"
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
