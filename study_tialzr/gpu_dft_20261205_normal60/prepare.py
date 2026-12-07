"""Stage fresh Normal inputs from the immutable worklist used by job 21043708."""
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from cpu_overlap import CPU_ROOT, tags, verify_inputs
from validate import sha


ROOT = Path(__file__).resolve().parent
PARENT = Path("/misc/home6/u2626/tialzr-gpu-dft-20261204-02")
RUN = PARENT.parent/"tialzr-gpu-dft-20261205-normal60-01"
FILES = ("INCAR", "POSCAR", "POTCAR", "KPOINTS")


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp, path)


def main():
    if ROOT != RUN or subprocess.check_output(["id","-un"]).strip() != b"u2626":
        raise RuntimeError("Unexpected working directory or account")
    if list(ROOT.glob("submission.*.json")):
        raise RuntimeError("Inputs already submitted")
    previous = json.loads((PARENT/"submission.01.receipt.json").read_text())
    if previous["job_id"] != "21043708" or sha(PARENT/"manifest.json") != previous["hashes"]["manifest.json"]:
        raise ValueError("Unexpected previous run")
    manifest = json.loads((PARENT/"manifest.json").read_text())
    if sha(Path(manifest["gpu_binary"])) != manifest["gpu_binary_sha256"]:
        raise ValueError("GPU executable changed")
    for name in ("gpu-env.sh", "export_labels.py", "frozen_v2.csv"):
        expected = previous["hashes"].get(name,"5cc0079e60554b962dc3471b2ce4bbd7e700b2513486106088e64abfbb975312")
        if sha(PARENT/name) != expected:
            raise ValueError("Reference file changed: " + name)
        shutil.copyfile(PARENT/name, ROOT/name)
    rows = manifest["rows"]
    if len(rows) != 31 or len({r["id"] for r in rows}) != 31 or rows[0]["split"] != "control":
        raise ValueError("Unexpected prior worklist")
    summaries = []
    for row in rows:
        original = PARENT/"cases"/row["id"]
        case = ROOT/"cases"/row["id"]
        case.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            if sha(original/name) != row["input_sha256"][name]:
                raise ValueError("Original input changed: " + str(original/name))
            shutil.copyfile(original/name, case/name)
        before = (case/"INCAR").read_text()
        after, changed = re.subn(r"(?im)^(\s*ALGO\s*=\s*)Fast\b", r"\g<1>Normal", before)
        expected_tags = dict(tags(before), ALGO="NORMAL")
        if changed != 1 or tags(after) != expected_tags:
            raise ValueError("Unexpected INCAR in " + row["id"])
        (case/"INCAR").write_text(after)
        row["previous_incar_sha256"] = row["input_sha256"]["INCAR"]
        row["input_sha256"]["INCAR"] = sha(case/"INCAR")
        if (original/"source_hashes.json").exists():
            shutil.copyfile(original/"source_hashes.json",case/"source_hashes.json")
        if row["source"]:
            verify_inputs(CPU_ROOT/row["source"],case)
        prior = original/"cpu_overlap.json"
        if prior.exists():
            shutil.copyfile(prior,case/"prior_transfer.json")
        if "reference" in row and sha(Path(row["reference"])/"vasprun.xml") != manifest["control_cpu_xml_sha256"]:
            raise ValueError("Control reference changed")
        summaries.append({"id":row["id"],"mode":row["mode"],"algo":tags((case/"INCAR").read_text())["ALGO"]})
    manifest["previous_block"] = {"job":"21043708","workdir":str(PARENT),"manifest_sha256":sha(PARENT/"manifest.json")}
    manifest["block"] = dict(hours=60, gpus=2, gpu_type="A100", algo="Normal", report_interval_seconds=3600,
                             production_cases=30, controls=1, automatic_followups=0)
    write_json(ROOT/"manifest.json",manifest)
    write_json(ROOT/"preflight.json",dict(cases=summaries, inputs_verified=len(rows),
                                          production_modes=dict(Counter(r["mode"] for r in rows if r["split"]!="control")),
                                          manifest_sha256=sha(ROOT/"manifest.json")))
    print("Prepared and verified",len(rows),"Normal inputs",flush=True)


if __name__ == "__main__":
    main()
