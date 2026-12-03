"""Publish the verification receipt consumed by the single project dispatcher."""
import json
import os
import subprocess
import sys
from pathlib import Path


ops = Path(__file__).resolve().parent
base = ops.parent.parent
folder = base / "dft_pipline_stage/dft_calculations_fast/sqs_mod/alpha_Ti_Al19Ti94Zr15"


def atomic(name, value):
    target = ops / name
    tmp = ops / (name + ".tmp." + str(os.getpid()))
    tmp.write_text(value)
    os.replace(str(tmp), str(target))


def main():
    job = (ops / "receipt.21037058").read_text().strip()
    if not job.isdigit():
        raise ValueError("Invalid control job receipt")
    result = subprocess.run(
        [sys.executable, "-B", str(ops / "verify_canary.py"), str(folder), job],
        stdout=subprocess.PIPE, universal_newlines=True)
    report = json.loads(result.stdout)
    atomic("canary.check." + job + ".json", json.dumps(report, indent=2) + "\n")
    if result.returncode or report.get("ok") is not True or report.get("job") != job:
        print("Control verification pending or failed", job, report.get("error"))
        return 1
    if (ops / "receipt.21037058").read_text().strip() != job:
        raise ValueError("Control receipt changed during verification")
    atomic("canary.validated", job + "\n")
    print("Verified control", job, report["atoms"], "atoms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
