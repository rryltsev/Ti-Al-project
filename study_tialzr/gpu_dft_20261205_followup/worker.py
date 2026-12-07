"""Dual-A100 follow-up. Each geometry has an independent outcome."""
import ctypes
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

import cpu_overlap
from export_labels import export
from progress import Progress
from validate import restart_geometry, sha, validate, xml_steps


ROOT = Path(__file__).resolve().parent
FILES = ("POSCAR", "INCAR", "KPOINTS", "POTCAR")
JOB = os.environ.get("SLURM_JOB_ID", "")
DRAIN = False


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def save_text(path, value):
    tmp = path.with_name("." + path.name + ".next")
    tmp.write_text(value)
    os.replace(tmp, path)


def save(path, data):
    save_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def now():
    return dt.datetime.now().astimezone().isoformat()


def checked(command):
    return subprocess.check_output(command, text=True, timeout=45).strip()


def allocation_times():
    fields = checked(["scontrol", "show", "job", "-o", JOB])
    return [dt.datetime.fromisoformat(re.search(r"\b"+key+r"=(\S+)", fields).group(1)).timestamp()
            for key in ("StartTime","EndTime")]


def drain(signum, frame):
    global DRAIN
    DRAIN = True


def device():
    driver = ctypes.CDLL("libcuda.so.1")
    count, ordinal = ctypes.c_int(), ctypes.c_int()
    name = ctypes.create_string_buffer(128)
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or count.value != 2:
        raise RuntimeError("CUDA driver did not expose two GPUs")
    labels = []
    for i in range(count.value):
        if driver.cuDeviceGet(ctypes.byref(ordinal), i) or driver.cuDeviceGetName(name, len(name), ordinal):
            raise RuntimeError("Cannot identify GPU %d" % i)
        label = name.value.decode()
        if "A100" not in label:
            raise RuntimeError("Unexpected GPU " + label)
        labels.append(label)
    return labels


def qualify(row, attempt, manifest):
    ref = Path(row["reference"])/"vasprun.xml"
    if sha(ref) != manifest["control_cpu_xml_sha256"]:
        raise ValueError("CPU reference changed")
    _, species, cpu = xml_steps(ref)
    _, gpu_species, gpu = xml_steps(attempt/"vasprun.xml")
    if species != gpu_species or len(cpu) != 1 or len(gpu) != 1:
        raise ValueError("CPU/GPU geometry or step count differs")
    a, b = cpu[0], gpu[0]
    def delta(key):
        return max(abs(u-v) for x,y in zip(a[key], b[key]) for u,v in zip(x,y))
    metrics = {"delta_e_meV_atom":1000*abs(a["toten"]-b["toten"])/len(species),
               "max_delta_force_eV_A":delta("forces"), "max_delta_stress_GPa":0.1*delta("stress")}
    tolerances = {"delta_e_meV_atom":1.0, "max_delta_force_eV_A":0.01, "max_delta_stress_GPa":0.10}
    ok = (delta("positions") < 1e-6 and delta("cell") < 1e-6
          and all(metrics[k] <= v for k,v in tolerances.items()))
    save(attempt/"qualification.json", dict(passed=ok, metrics=metrics, limits=tolerances))
    if not ok:
        raise ValueError("CPU/GPU qualification failed: " + str(metrics))


def execute(attempt, mode, end):
    args = [os.environ["OMPI"] + "/bin/mpirun", "--map-by", "slot", "--bind-to", "none",
            "-np", "2", os.environ["VASP"]]
    stop = False
    scf_failed = False
    with (attempt/"vasp.log").open("w") as log:
        process = subprocess.Popen(args, cwd=attempt, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        carry = b""
        with (attempt/"vasp.log").open("rb") as trace:
            while process.poll() is None:
                remaining = end - time.time()
                if mode == "relax" and not scf_failed:
                    recent = carry + trace.read(262144)
                    scf_failed = b"electronic self-consistency was not achieved" in recent
                    carry = recent[-80:]
                    if scf_failed:
                        # No frame from a trajectory that already failed SCF can pass our label check.
                        (attempt/"STOPCAR").write_text("LABORT = .TRUE.\n")
                if (DRAIN or remaining < 360) and not stop:
                    if mode == "relax" and not scf_failed:
                        (attempt/"STOPCAR").write_text("LSTOP = .TRUE.\n")
                    stop = True
                if remaining < 110 and mode == "spe" and not (attempt/"STOPCAR").exists():
                    (attempt/"STOPCAR").write_text("LABORT = .TRUE.\n")
                if remaining < 65:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=10)
                    break
                time.sleep(4)
    return process.returncode, stop, scf_failed


def ready_restart(attempt):
    try:
        return str(restart_geometry(attempt))
    except (ValueError, OSError, IndexError):
        return ""


def run_case(row, manifest, end):
    case = ROOT/"cases"/row["id"]
    receipt = case/"state.json"
    state = read(receipt)
    if state.get("state") not in (None,"waiting","cpu_active","cpu_review"):
        return state["state"]
    for name in FILES:
        if sha(case/name) != row["input_sha256"][name]:
            raise RuntimeError("Staged input changed: " + str(case/name))
    previous = sorted(case.glob("attempt-*"))
    if previous:
        raise RuntimeError("Unreconciled attempt in " + str(case))
    if not cpu_overlap.claim(row,case):
        overlap = read(case/"cpu_overlap.json")
        state_name = overlap["state"] if overlap["state"] in ("cpu_active","cpu_accepted") else "cpu_review"
        save(receipt,dict(state=state_name, cpu_record=overlap, time=now(),error=overlap.get("last_skip","")))
        return state_name
    attempt = case/("attempt-%02d" % (len(previous)+1))
    attempt.mkdir()
    for name in FILES:
        shutil.copyfile(case/name, attempt/name)
    active = dict(state="running", workdir=str(attempt), job=JOB, algo="Normal",
                  time=now(), poscar_sha256=sha(attempt/"POSCAR"))
    save(attempt/"run.json",active)
    save(receipt,active)
    print(now(), row["id"], "started", str(attempt), flush=True)
    rc, stopped, scf_failed = execute(attempt,row["mode"],end)
    try:
        if scf_failed:
            raise ValueError("SCF not converged during relaxation")
        if rc:
            raise ValueError("mpirun exit code %s" % rc)
        summary = validate(attempt,row["mode"])
        label_state = "accepted"
        if "reference" in row:
            qualify(row, attempt, manifest)
        elif read(ROOT/"cases"/manifest["rows"][0]["id"]/"state.json").get("state") != "accepted":
            label_state = "converged_pending_control"
        final = dict(active, state=label_state, finished=now(), **summary)
    except (ValueError, KeyError, IndexError, OSError, ET.ParseError) as exc:
        reason = str(exc)
        restart = ready_restart(attempt) if row["mode"] == "relax" else ""
        if scf_failed or ("SCF not converged" in reason and not stopped):
            status = "scf_unconverged"
        elif stopped:
            status = "walltime_interrupted"
        elif "ionic accuracy" in reason:
            status = "ionic_unconverged"
        else:
            status = "failed"
        final = dict(active, state=status, error=reason, exit_code=rc, finished=now(), restart=restart)
    save(receipt, final)
    save(attempt/"outcome.json", final)
    cpu_overlap.finish(row,case,final["state"] == "accepted")
    print(now(),row["id"], final["state"],final.get("error",""),flush=True)
    return final["state"]


def update_results(rows):
    records = []
    for row in rows:
        state = read(ROOT/"cases"/row["id"]/"state.json")
        status = state.get("state")
        if row["split"] == "control" or status not in ("accepted","cpu_accepted"):
            continue
        if status == "cpu_accepted":
            owner = state["cpu_record"]
            record = dict(hardware="CPU",workdir=str(cpu_overlap.CPU_ROOT/row["source"]),
                          job=owner["job"],vasp_xml_sha256=owner["label"]["vasp_xml_sha256"])
        else:
            record = dict(hardware="GPU",workdir=state["workdir"],job=state["job"],
                          vasp_xml_sha256=state["vasp_xml_sha256"])
        records.append(dict(row,config_id="dft-20261205-followup/"+row["id"],**record))
    target = ROOT/"results.jsonl"
    save_text(target, "".join(json.dumps(r,sort_keys=True)+"\n" for r in records))
    return records


def process_worklist(rows, manifest, end):
    def process(row):
        if DRAIN or end-time.time() < 420:
            return False
        result = run_case(row,manifest,end)
        if result in ("accepted","cpu_accepted"):
            update_results(rows)
        return True

    for row in rows:
        if not process(row):
            return
    # Revisit CPU-owned and uncertain transfers once after the other work.
    # An active CPU calculation keeps its allocation.
    for row in rows:
        status = read(ROOT/"cases"/row["id"]/"state.json").get("state")
        if status in ("cpu_active","cpu_review") and not process(row):
            return


def main():
    import fcntl

    if not JOB.isdigit() or checked(["id","-un"]) != "u2626":
        raise RuntimeError("Expected u2626 GPU allocation")
    lock = (ROOT/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest = read(ROOT/"manifest.json")
    if sha(Path(os.environ["VASP"])) != manifest["gpu_binary_sha256"]:
        raise RuntimeError("Unexpected VASP executable")
    start, end = allocation_times()
    save(ROOT/("allocation-"+JOB+".json"),dict(job=JOB, start=now(), gpu=device(),
                                               hostname=os.uname().nodename, end_epoch=end))
    signal.signal(signal.SIGUSR1,drain)
    rows = manifest["rows"]
    if rows[0]["split"] != "control":
        raise ValueError("Missing mandatory GPU control")
    progress = Progress(ROOT,rows,JOB,start,end)
    progress.begin()
    event = "aborted"
    try:
        process_worklist(rows,manifest,end)
        records = update_results(rows)
        if records:
            output = ROOT/"exports"/sha(ROOT/"results.jsonl")[:16]
            if not output.exists():
                export(ROOT/"results.jsonl",output)
        event = "walltime" if DRAIN or end-time.time()<420 else "finished"
    finally:
        progress.finish(event)


if __name__ == "__main__":
    main()
