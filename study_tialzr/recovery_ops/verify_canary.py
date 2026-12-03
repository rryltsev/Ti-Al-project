"""Read-only acceptance check for the 128-atom static Ti-Al-Zr control job."""

import argparse
import collections
import datetime
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numbers(text, width):
    values = [float(token) for token in text.split()]
    require(len(values) == width and all(map(math.isfinite, values)),
            "Invalid numeric row, expected {} finite values".format(width))
    return values


def check_accounting(folder, job, report):
    fields = "JobIDRaw,JobName,State,ExitCode,DerivedExitCode,Start,WorkDir"
    environment = os.environ.copy()
    environment.update({"TZ": "UTC", "SLURM_TIME_FORMAT": "%Y-%m-%dT%H:%M:%S"})
    output = subprocess.check_output(
        ["sacct", "-n", "-P", "-j", job, "-o", fields], env=environment,
        universal_newlines=True, timeout=30)
    rows = {line.split("|")[0]: line.split("|") for line in output.splitlines() if line}
    batch = rows.get(job)
    step = rows.get(job + ".0")
    require(batch and step, "Missing allocation or VASP step in sacct")
    report["slurm"] = {"allocation": batch[2], "exit": batch[3], "derived": batch[4],
                       "step": step[1:4], "start_utc": batch[5], "workdir": batch[6]}
    require(Path(batch[6]).resolve() == folder, "Allocation belongs to another directory")
    require(batch[2:5] == ["COMPLETED", "0:0", "0:0"], "Allocation failed or is unfinished")
    require(step[1:4] == ["vasp_std", "COMPLETED", "0:0"], "VASP step did not complete cleanly")
    return datetime.datetime.strptime(batch[5], "%Y-%m-%dT%H:%M:%S").replace(
        tzinfo=datetime.timezone.utc).timestamp()


def xml_labels(path):
    root = ET.parse(str(path)).getroot()
    symbols = [node.text.strip() for node in root.findall("./atominfo/array[@name='atoms']/set/rc/c[1]")]
    require(collections.Counter(symbols) == {"Al": 19, "Ti": 94, "Zr": 15},
            "Unexpected atom counts in vasprun.xml")
    steps = root.findall("./calculation")
    require(len(steps) == 1, "Expected one static calculation")
    require(root.findtext("./parameters//i[@name='NSW']", "").strip() == "0",
            "vasprun.xml does not identify a static calculation")
    calc = steps[0]
    force = [numbers(e.text, 3) for e in calc.findall("./varray[@name='forces']/v")]
    stress = [numbers(e.text, 3) for e in calc.findall("./varray[@name='stress']/v")]
    require(len(force) == 128 and len(stress) == 3, "Incomplete force or stress array")
    energy = numbers(calc.findtext("./energy/i[@name='e_fr_energy']", ""), 1)[0]
    sigma0 = numbers(calc.findtext("./energy/i[@name='e_0_energy']", ""), 1)[0]
    return energy, sigma0, force, stress, len(calc.findall("./scstep"))


def outcar_labels(path):
    text = path.read_text(errors="replace")
    require("Voluntary context switches" in text and "General timing and accounting" in text,
            "OUTCAR termination footer missing")
    require(re.search(r"aborting loop because EDIFF (?:is|was) reached", text, re.I),
            "OUTCAR does not confirm EDIFF convergence")
    energies = re.findall(r"free\s+energy\s+TOTEN\s*=\s*(\S+)\s+eV", text)
    stresses = re.findall(r"^\s*in kB\s+(.+)$", text, re.M)
    forces = re.split(r"TOTAL-FORCE\s*\(eV/Angst\)", text)
    require(energies and stresses and len(forces) > 1, "OUTCAR is missing E/F/stress")
    block = forces[-1].lstrip().splitlines()
    require(len(block) >= 130 and block[0].strip().startswith("---") and
            block[129].strip().startswith("---"), "Expected 128 OUTCAR force rows")
    return (numbers(energies[-1], 1)[0], [numbers(row, 6)[3:] for row in block[1:129]],
            numbers(stresses[-1], 6))


def verify(folder, job, report):
    require(job.isdigit(), "Expected numeric Slurm job ID")
    require(folder.name == "alpha_Ti_Al19Ti94Zr15" and folder.parent.name == "sqs_mod",
            "Unexpected control directory")
    start = check_accounting(folder, job, report)
    status = (folder / ".status").read_text().strip()
    report["status"] = status
    require(status == "DONE", "Pipeline has not recorded DONE")
    logfile = folder / ("slurm-" + job + ".out")
    for path in (logfile, folder / "OUTCAR", folder / "vasprun.xml", folder / ".status"):
        require(path.stat().st_mtime >= start, "{} predates this allocation".format(path.name))
    log = logfile.read_text(errors="replace")
    require(re.search(r"vasp\.\d+\.\d+", log, re.I) and
            re.search(r"^\s*(?:DAV|RMM|CG|DIA):\s*\d+", log, re.M),
            "Job-specific log lacks VASP banner or electronic iterations")
    energy, sigma0, force, stress, count = xml_labels(folder / "vasprun.xml")
    out_energy, out_force, out_stress = outcar_labels(folder / "OUTCAR")
    require(count > 0, "No electronic iterations in vasprun.xml")
    # VASP OUTCAR uses XX YY ZZ XY YZ ZX. XML stores a symmetric 3x3 matrix.
    stress_idx = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]
    delta_e = abs(energy - out_energy)
    delta_f = max(abs(x - y) for row, other in zip(force, out_force) for x, y in zip(row, other))
    delta_s = max(abs(stress[a][b] - val) for (i, j), val in zip(stress_idx, out_stress)
                  for a, b in ((i, j), (j, i)))
    report.update(composition={"Al": 19, "Ti": 94, "Zr": 15}, atoms=128,
                  electronic_iterations=count, toten_eV=energy, energy_sigma0_eV=sigma0,
                  max_force_eV_A=max(math.sqrt(sum(x*x for x in row)) for row in force),
                  stress_kbar=stress, delta_energy_eV=delta_e,
                  max_delta_force_eV_A=delta_f, max_delta_stress_kbar=delta_s)
    require(delta_e <= 2e-5 and delta_f <= 2e-5 and delta_s <= 1e-3,
            "OUTCAR and XML disagree beyond printed precision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workdir", type=Path)
    parser.add_argument("job")
    args = parser.parse_args()
    folder = args.workdir.resolve()
    report = {"ok": False, "workdir": str(folder), "job": args.job}
    try:
        verify(folder, args.job, report)
        report["ok"] = True
    except (ValueError, OSError, ET.ParseError, subprocess.SubprocessError) as error:
        report["error"] = str(error)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
