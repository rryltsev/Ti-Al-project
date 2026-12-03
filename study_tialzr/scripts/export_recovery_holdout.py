"""Collect the eight Ti-Al-Zr static jobs into a separate, immutable holdout batch."""
import argparse
import csv
import hashlib
import inspect
import io
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
STUDY = SCRIPTS.parent
PAIRS = [
    ("21037058", "sqs_mod/alpha_Ti_Al19Ti94Zr15", "21037062", "strain/alpha_Ti_sqs_normal_-0.005_1302"),
    ("21037059", "sqs_mod/beta_Ti_Al15Ti93Zr20", "21037063", "strain/beta_Ti_sqs_shear_0.02_1927"),
    ("21037060", "sqs_mod/alpha_Ti_Al6Ti114Zr8", "21037064", "strain/alpha_Ti_sqs_random_0.01_916"),
    ("21037061", "sqs_mod/beta_Ti_Al31Ti82Zr15", "21037065", "strain/beta_Ti_sqs_volume_1.04_1669"),
]


def collect_remote(base, expected, pairs, reader, checker):
    """Executed on the login node. Every filesystem and scheduler operation is read-only."""
    import collections
    import datetime
    import getpass
    import hashlib
    import re
    import subprocess
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from ase.io import read as read_atoms

    np = reader["np"]
    check = checker["require"]
    check(getpass.getuser() == "u2626", "Source account must be u2626")
    root = Path(base).resolve()
    project = root / "dft_pipline_stage/dft_calculations_fast"
    ops = root / "logs/tialzr_recovery_20261202"
    check(project.is_dir() and ops.is_dir(), "Project or recovery receipts directory missing")

    def read_token(path):
        return path.read_text().strip() if path.exists() else ""

    def file_sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def latest_attempts():
        raw = subprocess.check_output(
            ["sacct", "-nPX", "-u", "u2626", "-S", "2026-12-01T00:00:00",
             "-o", "JobIDRaw,Submit,WorkDir%500"], universal_newlines=True, timeout=60)
        latest = {}
        names = {str((project / rel).resolve()) for rel in expected}
        for line in raw.splitlines():
            job, submit, folder = line.split("|")[:3]
            if not job.isdigit() or not folder:
                continue
            folder = folder.replace("/home/u2626/_scratch2/sacred_anchor_dataset/", str(root) + "/", 1)
            if folder in names:
                latest[folder] = max(latest.get(folder, ("", 0)), (submit, int(job)))
        return latest

    latest = None
    records = []
    for original, bulk, strain_original, strain in pairs:
        topology = bulk.split("/")[1].split("_Al")[0]
        for old, rel in ((original, bulk), (strain_original, strain)):
            folder = (project / rel).resolve()
            status = read_token(folder / ".status")
            receipt = ops / ("receipt." + old)
            job = read_token(receipt)
            outcome = ops / ("outcome." + old)
            row = dict(directory=rel, old_job=old, job=job or None, status=status, pair=bulk,
                       host=topology, baseline_host_split="test" if topology == "beta_Ti" else "train")
            records.append(row)
            if not job:
                row["state"] = "awaiting_recovery_receipt"
                continue
            if status != "DONE" or not read_token(outcome):
                row["state"] = "failed" if read_token(outcome) == "FAILED " + job else "not_ready"
                continue
            try:
                check(job.isdigit() and job != old and read_token(outcome) == "DONE " + job,
                      "Inconsistent dispatcher receipt or final status: " + rel)
                if old == "21037058" and read_token(ops / "canary.validated") != job:
                    row["state"] = "awaiting_control_validation"
                    continue
                if latest is None:
                    latest = latest_attempts()
                check(latest.get(str(folder), ("", 0))[1] == int(job), "Receipt is not latest allocation: " + rel)
                start = checker["check_accounting"](folder, job, row)
                inputs = expected[rel]
                for name, digest in inputs["hashes"].items():
                    check(file_sha(folder / name) == digest, "Changed input: " + rel + "/" + name)
                xml = folder / "vasprun.xml"
                out = folder / "OUTCAR"
                log = folder / ("slurm-" + job + ".out")
                for path in (xml, out, log, folder / ".status", outcome):
                    check(path.stat().st_mtime >= start, "{} predates job {}".format(path, job))
                logtext = log.read_text(errors="replace")
                check(re.search(r"vasp\.\d+\.\d+", logtext, re.I) and
                      re.search(r"^\s*(?:DAV|RMM|CG|DIA):\s*\d+", logtext, re.M), "Missing VASP/SCF log: " + rel)
                data = xml.read_bytes()
                tree = ET.fromstring(data)
                steps = tree.findall("./calculation")
                check(len(steps) == 1 and tree.findtext("./parameters//i[@name='NSW']", "").strip() == "0",
                      "Expected a completed single-point calculation: " + rel)
                n_scf = len(steps[0].findall("scstep"))
                nelm = int(tree.findtext("./parameters//i[@name='NELM']"))
                ediff = float(tree.findtext("./parameters//i[@name='EDIFF']"))
                check(0 < n_scf <= nelm and ediff > 0 and np.isfinite(ediff), "Invalid SCF metadata: " + rel)
                d = reader["parse_xml"](data, 0)
                counts = dict(collections.Counter(d["symbols"]))
                check(counts == inputs["elements"] and set(counts) == {"Ti", "Al", "Zr"} and sum(counts.values()) == 128,
                      "Unexpected XML composition: " + rel)
                initial = read_atoms(str(folder / "POSCAR"), format="vasp")
                check(initial.get_chemical_symbols() == d["symbols"] and
                      np.max(np.abs(np.asarray(initial.cell) - d["cell"])) <= 2e-6, "XML cell or atom order differs from POSCAR: " + rel)
                delta = d["pos"] - initial.get_scaled_positions(wrap=False)
                shift = float(np.max(np.linalg.norm((delta - np.rint(delta)) @ d["cell"], axis=1)))
                check(shift <= 2e-6, "XML positions differ from static input: " + rel)
                # Also checks for actual EDIFF termination and normal VASP footer.
                energy, forces, stress6 = checker["outcar_labels"](out)
                indices = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)]
                check(abs(energy - d["toten"]) <= 2e-5 and np.max(np.abs(d["forces"] - np.array(forces))) <= 2e-5
                      and all(abs(d["raw_stress"][a,b]-val) <= 1e-3 and abs(d["raw_stress"][b,a]-val) <= 1e-3
                              for (a,b),val in zip(indices,stress6)), "OUTCAR/XML labels disagree: " + rel)
                geom = reader["geometry_hash"](d)
                volume = float(np.linalg.det(d["cell"]))
                check(volume > 0 and np.isfinite(volume), "Invalid volume: " + rel)
                xml_sha = hashlib.sha256(data).hexdigest()
                provenance = dict(directory=rel, core_source="vasprun.xml", core_step_1based=1,
                                  core_source_sha256=xml_sha, core_geometry_sha256=geom, domain=rel.split("/")[0],
                                  topology=topology, parent_group=bulk, core_stage="singlepoint",
                                  toten_eV=d["toten"], E_sigma0_eV=d["e0"], V_A3=volume,
                                  Fmax_eV_A=float(np.linalg.norm(d["forces"], axis=1).max()), Si=0, **counts)
                xyz = reader["render"](provenance, d)
                # Re-read provenance after all file reads to catch a concurrent retry or archival pass.
                check(read_token(receipt) == job and read_token(outcome) == "DONE " + job and
                      read_token(folder / ".status") == status and file_sha(xml) == xml_sha,
                      "Source changed during export: " + rel)
                row.update(state="ready", geometry_sha256=geom, composition=counts, input_sha256=inputs["hashes"],
                           source_xml_sha256=xml_sha, outcar_sha256=file_sha(out), slurm_log_sha256=file_sha(log),
                           source_step_1based=1, electronic_iterations=n_scf, NELM=nelm, EDIFF_eV=ediff,
                           max_poscar_xml_displacement_A=shift,
                           energy_eV_cell=d["toten"], E_sigma0_eV_cell=d["e0"], volume_A3=volume, extxyz=xyz)
            except (ValueError, TypeError, KeyError, IndexError, OSError, ET.ParseError, AssertionError) as error:
                row.update(state="rejected", reason=str(error))
    return {"asof": datetime.datetime.now().astimezone().isoformat(), "records": records}


def fetch(args):
    checker = (STUDY / "recovery_ops/verify_canary.py").read_text(encoding="utf-8")
    reader = (SCRIPTS / "vasp_snapshot_reader.py").read_text(encoding="utf-8")
    targets = json.loads((STUDY / "recovery_ops/expected_inputs.json").read_text(encoding="utf-8"))
    if set(targets) != {v for p in PAIRS for v in (p[1], p[3])}:
        raise ValueError("Expected the eight original paths and input fingerprints")
    program = ("import json\nr={'__name__':'vasp_snapshot_reader'}\nc={'__name__':'verify_canary'}\n"
               + "exec(" + repr(reader) + ",r)\nexec(" + repr(checker) + ",c)\n"
               + inspect.getsource(collect_remote)
               + "\nprint(json.dumps(collect_remote(" + repr(args.remote_root) + "," + repr(targets)
               + "," + repr(PAIRS) + ",r,c),allow_nan=False))\n")
    if args.ssh.startswith("-") or not re.fullmatch(r"[\w.@-]+", args.ssh):
        raise ValueError("Expected an SSH alias or user@host")
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", args.ssh,
           "OPENBLAS_NUM_THREADS=1 " + shlex.quote(args.remote_python) + " -B -"]
    return json.loads(subprocess.check_output(cmd, input=program.encode("utf-8"), timeout=360))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline():
    path = STUDY / "data/membership.csv"
    expected = json.loads((STUDY / "data/checks.json").read_text(encoding="utf-8"))["sha256"]["membership.csv"]
    # The recorded archive uses CSV CRLF. A Git client can check out the same text with LF.
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Frozen membership differs from the audited baseline")
    geom = {r["geom"] for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig")))}
    if len(geom) != 1771 or any(not re.fullmatch(r"[0-9a-f]{64}", h) for h in geom):
        raise ValueError("Incomplete baseline geometry index")
    return expected, geom


def assemble(result, output, version, digest, frozen):
    prior = {}
    for p in sorted(output.glob("*/manifest.json")):
        batch = json.loads(p.read_text(encoding="utf-8"))
        if batch.get("schema") != 1 or batch.get("baseline_membership_sha256") != digest:
            raise ValueError("Incompatible manifest: " + str(p))
        if file_hash(p.with_name("holdout.extxyz")) != batch["extxyz_sha256"]:
            raise ValueError("Prior published batch changed: " + str(p))
        for r in batch["records"]:
            if r["state"] == "exported":
                prior[r["geometry_sha256"]] = batch["version"]
    records, frames = [], []
    for source in result["records"]:
        row = dict(source)
        xyz = row.pop("extxyz", None)
        if row["state"] == "ready":
            geom = row["geometry_sha256"]
            if geom in frozen:
                row["state"] = "duplicate_frozen"
            elif geom in prior:
                row.update(state="duplicate_recovery", duplicate_version=prior[geom])
            else:
                lines = xyz.splitlines(keepends=True)
                if len(lines) != 130 or not lines[1].endswith("\n") or geom not in lines[1]:
                    raise ValueError("Unexpected extended XYZ block: " + row["directory"])
                lines[1] = lines[1].rstrip("\n") + " split=external_holdout slurm_job=" + row["job"] + "\n"
                frames.append("".join(lines))
                row["state"] = "exported"
                prior[geom] = version
        records.append(row)
    payload = "".join(frames).encode("utf-8")
    manifest = dict(schema=1, version=version, snapshot_time=result["asof"], role="external_holdout",
                    baseline_membership_sha256=digest, n_frames=len(frames), records=records,
                    extxyz_sha256=hashlib.sha256(payload).hexdigest())
    return manifest, payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", required=True, help="New immutable batch name, e.g. 2026-12-03a")
    p.add_argument("--dry-run", action="store_true", help="Check Slurm and every ready frame without writing files")
    p.add_argument("--output-root", type=Path, default=STUDY / "recovery_holdouts")
    p.add_argument("--ssh", default="umt-u2626")
    p.add_argument("--remote-python", default="/home/u2626/.conda/envs/ase_project_grace_upd/bin/python")
    p.add_argument("--remote-root", default="/misc/home6/u2626/sacred_anchor_dataset")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", args.version):
        p.error("Use a new version name made of letters, digits, dot, dash or underscore")
    out = args.output_root.resolve()
    if out == (STUDY / "data").resolve() or (STUDY / "data").resolve() in out.parents:
        p.error("A recovery batch may not be written under the frozen data directory")
    dest = out / args.version
    if dest.exists() and not args.dry_run:
        p.error("Version already published: " + str(dest))
    digest, frozen = baseline()
    result = fetch(args)
    if args.dry_run:
        report, _ = assemble(result, out, args.version, digest, frozen)
    else:
        out.mkdir(parents=True, exist_ok=True)
        lock = out / ".export-in-progress"
        lock.mkdir()
        try:
            if dest.exists():
                p.error("Version already published: " + str(dest))
            report, payload = assemble(result, out, args.version, digest, frozen)
            if payload:
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    stage = Path(tmp) / "batch"
                    stage.mkdir()
                    (stage / "holdout.extxyz").write_bytes(payload)
                    (stage / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                    stage.rename(dest)
        finally:
            lock.rmdir()
    print(json.dumps({"snapshot": report["snapshot_time"], "version": args.version, "dry_run": args.dry_run,
                      "new_frames": report["n_frames"], "published": str(dest) if not args.dry_run and report["n_frames"] else None,
                      "jobs": [(r["directory"], r["job"], r["status"], r["state"], r.get("reason")) for r in report["records"]]}, indent=2))
    return int(any(r["state"] == "rejected" for r in report["records"]))


if __name__ == "__main__":
    sys.exit(main())

