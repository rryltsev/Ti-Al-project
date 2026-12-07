"""Transfer an exact, pending Apollo SPE to the calling A100 worker.

The worker serializes access to each case through VASP completion. claim returns
True to run VASP and False to skip this invocation. finish records its validated
outcome. Both functions leave the legacy work directory and its receipts intact.
"""
import datetime as dt
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import xml.etree.ElementTree as ET

from validate import read_attempt


PROJECT = Path("/misc/home6/u2626/sacred_anchor_dataset")
CPU_ROOT = PROJECT / "dft_pipline_stage/dft_calculations_fast"
RECEIPTS = PROJECT / "logs/tialzr_recovery_20261202"
INPUTS = ("POSCAR", "POTCAR", "KPOINTS", "INCAR")
DISPATCH_LOG = PROJECT / "logs/batcher_fast/dft_batcher_fast.log"


def dispatch_jobs(source):
    token = "SUBMITTED: " + source + " -> job "
    with DISPATCH_LOG.open(errors="replace") as stream:
        return [line.split(token,1)[1].split()[0] for line in stream if token in line]


def reserve_unqueued(row, case, source, record):
    """The ordinary dispatcher skips an existing non-RETRY marker."""
    marker = source/".status"
    own = case/"cpu_reservation"
    if not own.exists():
        own.write_text("GPU_RESERVED " + os.environ["SLURM_JOB_ID"] + " " + str(case) + "\n")
    if not marker.exists():
        verify_no_outputs(source)
        require(not dispatch_jobs(row["source"]), "unmarked source with CPU history")
        try:
            os.link(own,marker)
        except FileExistsError:
            pass
    require(marker.exists() and marker.samefile(own), "source has a different owner")
    # A dispatcher which had already passed its existence check must first finish
    # its launch loop. Its subsequent loops see our marker. Check live jobs again.
    with DISPATCH_LOG.open("rb") as stream:
        stream.seek(0,2)
        expire = time.monotonic()+210
        while time.monotonic()<expire:
            if b"Sleeping for" in stream.read():
                break
            time.sleep(3)
        else:
            raise ValueError("dispatcher cycle not yet confirmed")
    require(marker.exists() and marker.samefile(own) and not live_matches(source)
            and not dispatch_jobs(row["source"]), "CPU dispatch raced the reservation")
    verify_no_outputs(source)
    verify_inputs(source,case)
    record.update(state="gpu_reserved",gpu_job=os.environ["SLURM_JOB_ID"])
    save(case,record)
    return True


def run(*args):
    return subprocess.check_output(args, universal_newlines=True, timeout=20).strip()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def save(case, record):
    path = case / "cpu_overlap.json"
    tmp = path.with_suffix(".{}.tmp".format(os.getpid()))
    record["updated"] = dt.datetime.now().astimezone().isoformat()
    with tmp.open("w") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(tmp), str(path))


def load(case):
    path = case / "cpu_overlap.json"
    return json.loads(path.read_text()) if path.exists() else {}


def tags(text):
    result = {}
    for line in text.splitlines():
        for clause in re.split(r"[!#]", line, maxsplit=1)[0].split(";"):
            if "=" not in clause:
                continue
            name, val = clause.split("=", 1)
            key = name.strip().upper()
            require(key not in result, "ambiguous duplicate INCAR setting " + key)
            result[key] = " ".join(val.upper().split())
    return result


def verify_inputs(source, case):
    expected = json.loads((case / "source_hashes.json").read_text())
    for name in INPUTS:
        digest = expected[name]
        require(re.fullmatch(r"[0-9a-f]{64}", digest), "invalid staged SHA-256 for " + name)
        if name != "INCAR":
            require(hashlib.sha256((source / name).read_bytes()).hexdigest() == digest,
                    "CPU input changed: " + name)
        if name != "INCAR":
            require(hashlib.sha256((case / name).read_bytes()).hexdigest() == digest,
                    "GPU input differs: " + name)
    cpu = tags((source / "INCAR").read_text())
    gpu = tags((case / "INCAR").read_text())
    require(cpu.get("NSW", "0") == "0" and gpu.pop("NCORE", None) == "1",
            "expected a static calculation with GPU NCORE=1")
    cpu.pop("NCORE", None)
    require(gpu.pop("ALGO", None) == "NORMAL" and cpu.pop("ALGO", None) in ("FAST","NORMAL"),
            "unexpected CPU/GPU electronic solver")
    require(cpu == gpu, "GPU and CPU INCAR physics differ")


def live_matches(source):
    out = run("squeue", "-h", "-u", "u2626", "-o", "%i|%T|%P|%r|%Q|%Z")
    result = []
    for line in out.splitlines():
        job, state, partition, reason, priority, directory = line.split("|")
        if Path(directory).resolve() == source:
            result.append((job, state, partition, reason, int(priority)))
    return result


def accounting(job, source):
    raw = run("sacct", "-nP", "-j", job, "-o",
              "JobIDRaw,User,Partition,WorkDir%500,State%40,ElapsedRaw,NodeList%250")
    rows = [line.split("|") for line in raw.splitlines() if line]
    if len(rows) != 1:
        return False
    jid, user, part, directory, state, elapsed, nodes = rows[0]
    return (jid == job and user == "u2626" and part == "apollo"
            and Path(directory).resolve() == source and state.split()[:1] == ["CANCELLED"]
            and elapsed == "0" and nodes.strip().lower() in ("none assigned", "(null)", ""))


def verify_no_outputs(source):
    require(not any((source / name).exists() for name in
                    ("OUTCAR", "OSZICAR", "vasprun.xml", "vaspout.h5", "STOPCAR"))
            and not any((source / "vaspout").glob("*.h5")), "CPU source already has output or STOPCAR")


def terminal_source(row, source, case, record):
    """Recompute terminal failed labels including legacy DONE with unconverged SCF."""
    job = str(row["cpu_job"])
    require(job.isdigit(), "missing original CPU job ID")
    report = run("sacct", "-nPX", "-j", job, "-o",
                 "JobIDRaw,User,Partition,WorkDir%500,State%40,ExitCode,DerivedExitCode,Start,End")
    jid, user, partition, path, state, exitcode, derived, start, end = report.split("|")
    require((jid,user,partition,Path(path).resolve()) == (job,"u2626","apollo",source),
            "uncertain terminal CPU ownership")
    state = state.split()[0]
    marker = (source/".status").read_text().strip()
    if state == "CANCELLED":
        prior = case/"prior_transfer.json"
        previous = json.loads(prior.read_text()) if prior.is_file() else {}
        old_transfer = (previous.get("state") == "gpu_failed_recovery_required"
                        and previous.get("gpu_job") == "21043708" and previous.get("source") == row["source"]
                        and previous.get("job") == job)
        local_transfer = record.get("state") in ("cancel_requested","cpu_cancelled","gpu_failed_recovery_required")
        require((old_transfer or local_transfer) and accounting(job,source),
                "CPU cancellation was not an identified GPU transfer")
    else:
        require(state in ("COMPLETED","FAILED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL"),
                "CPU job still active or exit unknown: " + state)
    require(marker in ("DONE","PARTIAL","FAILED") or (state=="CANCELLED" and marker=="PENDING "+job),
            "CPU dispatcher still processing source: " + marker)
    evidence = dict(job=job, scheduler_state=state, exit=exitcode, derived_exit=derived, source_marker=marker)
    if state == "COMPLETED" and exitcode == derived == "0:0":
        start_s, end_s = (dt.datetime.fromisoformat(t).timestamp() for t in (start,end))
        for name in ("OUTCAR","vasprun.xml"):
            file = source/name
            require(not file.exists() or start_s-2 <= file.stat().st_mtime <= end_s+5,
                    "CPU output belongs to another time window")
        try:
            from ase.io import read
            import numpy as np
            checked, _, frames = read_attempt(source,"spe",gpu_run=False)
            staged = read(case/"POSCAR")
            delta = np.array(frames[0]["positions"])-staged.get_scaled_positions()
            require(np.max(abs(delta-np.rint(delta))) < 1e-6
                    and np.max(abs(np.array(frames[0]["cell"])-staged.cell.array)) < 1e-6,
                    "CPU label differs from staged geometry")
        except (ValueError, OSError, KeyError, IndexError, ET.ParseError) as exc:
            evidence["label_status"] = str(exc)
        else:
            record.update(state="cpu_accepted",job=job,cpu=evidence,label=checked)
            save(case,record)
            return False
    require(not live_matches(source), "new CPU job appeared during reconciliation")
    record.update(state="cpu_terminal_retry",job=job,cpu=evidence,gpu_job=os.environ["SLURM_JOB_ID"])
    save(case,record)
    return True


def claim(row, case_dir):
    if not row["source"]:
        return True
    case = Path(case_dir)
    record = load(case)
    try:
        require(getpass.getuser() == "u2626" and os.environ.get("SLURM_JOB_ID", "").isdigit(),
                "claim requires the u2626 batch allocation")
        require(row["mode"].lower() in ("spe", "static", "singlepoint"), "only exact SPEs can transfer")
        relative = Path(row["source"])
        source = (CPU_ROOT / relative).resolve()
        require(not relative.is_absolute() and ".." not in relative.parts
                and CPU_ROOT.resolve() in source.parents and len(relative.parts) == 2,
                "source outside allowed CPU workdirs")
        if record:
            require(record["id"] == row["id"] and record["source"] == row["source"],
                    "existing transfer record belongs to another configuration")
        else:
            record = {"id": row["id"], "source": row["source"], "state": "untouched"}
        verify_inputs(source, case)
        state = record["state"]
        require(state != "gpu_complete", "GPU result already accepted")
        rows = live_matches(source)
        if not rows:
            marker = source/".status"
            own = case/"cpu_reservation"
            if not marker.exists() or (own.exists() and marker.samefile(own)):
                return reserve_unqueued(row,case,source,record)
            history = dispatch_jobs(row["source"])
            require(history and history[-1].isdigit(), "CPU submit log missing for terminal case")
            return terminal_source(dict(row,cpu_job=history[-1]), source, case, record)
        if any(r[1] != "PENDING" for r in rows):
            record.update(state="cpu_active",cpu_jobs=rows)
            save(case,record)
            return False
        else:
            verify_no_outputs(source)
            require(state in ("untouched", "cpu_active", "defer_requested", "cancel_requested"),
                    "new CPU activity appeared after prior transfer")
            marker = (source / ".status").read_text().strip()
            require(re.fullmatch(r"PENDING [0-9]+", marker), "CPU marker is " + marker)
            job = marker.split()[1]
            pinned = row.get("cpu_job") or row.get("slurm_job") or record.get("job")
            require(not pinned or str(pinned) == job, "CPU job changed")
            require(len(rows) == 1 and rows[0][:3] == (job, "PENDING", "apollo"),
                    "expected one pending Apollo job at the exact workdir")
            _, _, _, reason, priority = rows[0]
            require(priority > 0 and reason in ("Priority", "Resources", "None"),
                    "held, ineligible or reserved CPU job: " + reason)
            receipts = [p.name for p in RECEIPTS.glob("receipt.*") if p.read_text().strip() == job]
            if not receipts:
                require(dispatch_jobs(row["source"]).count(job)==1, "missing exact CPU submission log entry")
                receipts = ["dispatcher-log:" + job]
            require(len(receipts) == 1, "no unique CPU master submission receipt")

            # In Slurm 23.02 scancel --state does its filtering in the client.
            # A future StartTime is set by slurmctld only while the job is still
            # pending. This short reservation automatically expires on worker loss.
            barrier = dt.datetime.now().replace(microsecond=0) + dt.timedelta(minutes=5)
            stamp = barrier.isoformat()
            record.update(state="defer_requested", job=job, receipt=receipts[0],
                          gpu_job=os.environ["SLURM_JOB_ID"], barrier=stamp)
            save(case, record)
            run("scontrol", "update", "JobId=" + job, "StartTime=" + stamp)
            fields = dict(re.findall(r"(?:^|\s)([A-Za-z][A-Za-z0-9:]*)=(\S+)",
                                      run("scontrol", "show", "job", "-o", job)))
            require(fields["JobId"] == job and fields["UserId"].startswith("u2626(")
                    and fields["JobState"] == "PENDING" and fields["Partition"] == "apollo"
                    and Path(fields["WorkDir"]).resolve() == source
                    and Path(fields["Command"]).resolve() == source / "run_vasp.sh"
                    and fields["EligibleTime"] == stamp and int(fields["Priority"]) > 0
                    and fields["Reason"] in ("BeginTime", "Priority", "Resources", "None")
                    and int(fields.get("Restarts", "0")) == 0,
                    "unable to verify pending CPU dispatch barrier")
            require((source / ".status").read_text().strip() == marker, "CPU ownership changed")
            verify_no_outputs(source)
            require(barrier - dt.datetime.now() > dt.timedelta(minutes=1), "dispatch barrier expiring")
            record["state"] = "cancel_requested"
            save(case, record)
            run("scancel", "--state=PENDING", "--partition=apollo", "--user=u2626", job)
            for attempt in range(6):
                if accounting(job, source) and not live_matches(source):
                    break
                if attempt < 5:
                    time.sleep(2)
            else:
                raise ValueError("pending CPU cancellation awaits accounting reconciliation")
        record.update(state="cpu_cancelled", gpu_job=os.environ["SLURM_JOB_ID"],
                      recovery="If GPU validation fails, retry this case or restore this CPU SPE.")
        record.pop("last_skip", None)
        save(case, record)
        return True
    except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
        own = case/"cpu_reservation"
        if own.exists():
            marker = CPU_ROOT/row["source"]/".status"
            if marker.exists() and marker.samefile(own):
                marker.unlink()
        if not record:
            record = {"id": row["id"], "source": row["source"], "state": "untouched"}
        record["last_skip"] = str(exc)
        save(case, record)
        print("CPU transfer skipped:", row["id"], str(exc), flush=True)
        return False


def finish(row, case_dir, success):
    if not row["source"]:
        return
    case = Path(case_dir)
    record = load(case)
    require(record.get("state") in ("cpu_cancelled", "cpu_terminal_retry", "gpu_reserved") and record["id"] == row["id"]
            and record["source"] == row["source"] and record["gpu_job"] == os.environ.get("SLURM_JOB_ID"),
            "no confirmed CPU transfer for this case and GPU allocation")
    if record["state"] == "gpu_reserved":
        marker = CPU_ROOT/row["source"]/".status"
        own = case/"cpu_reservation"
        if marker.exists() and marker.samefile(own):
            # Ordinary CPU dispatcher interprets the first field. The full record
            # identifies the GPU producer and its directory for downstream audit.
            if success:
                temp = marker.with_name(".gpu-status-" + record["gpu_job"])
                temp.write_text("DONE GPU " + record["gpu_job"] + " " + str(case/"state.json") + "\n")
                os.replace(temp,marker)
            else:
                marker.unlink()
    if success:
        record["state"] = "gpu_complete"
        record.pop("recovery", None)
    else:
        record.update(state="gpu_failed_recovery_required",
                      recovery="Retry the GPU case or restore the cancelled Apollo SPE from the original inputs.")
    save(case, record)
