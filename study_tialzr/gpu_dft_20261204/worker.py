"""Run a finite checked worklist inside successive dual-A100 allocations."""
import ctypes
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import cpu_overlap
from export_labels import export
from validate import GPUS, restart_geometry, sha, validate, xml_steps


ROOT = Path(__file__).resolve().parent
FILES = ("POSCAR", "INCAR", "KPOINTS", "POTCAR")
JOB = os.environ.get("SLURM_JOB_ID", "")
DRAIN = False
MAX_BLOCKS = 5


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


def deadline():
    fields = checked(["scontrol", "show", "job", "-o", JOB])
    expiry = re.search(r"\bEndTime=(\S+)", fields).group(1)
    return dt.datetime.fromisoformat(expiry).timestamp()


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
    with (attempt/"vasp.log").open("w") as log:
        process = subprocess.Popen(args, cwd=attempt, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        while process.poll() is None:
            remaining = end - time.time()
            if (DRAIN or remaining < 360) and not stop:
                # STOPCAR LSTOP finishes an ionic step. A short SPE can finish its SCF.
                if mode == "relax":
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
    return process.returncode, stop


def ready_restart(attempt):
    try:
        return str(restart_geometry(attempt))
    except (ValueError, OSError, IndexError):
        return ""


def run_case(row, manifest, end, index):
    case = ROOT/"cases"/row["id"]
    receipt = case/"state.json"
    state = read(receipt)
    if state.get("state") in ("accepted","cpu_owned","failed"):
        return state["state"]
    for name in FILES:
        if sha(case/name) != row["input_sha256"][name]:
            raise RuntimeError("Staged input changed: " + str(case/name))
    previous = sorted(case.glob("attempt-*"))
    if len(previous) >= 3:
        save(receipt, dict(state="failed", reason="attempt limit", time=now()))
        return "failed"
    if not cpu_overlap.claim(row,case):
        overlap = read(case/"cpu_overlap.json")
        state_name = "transfer_review" if overlap["state"] in (
            "defer_requested","cancel_requested","cpu_cancelled","gpu_failed_recovery_required") else "cpu_owned"
        save(receipt,dict(state=state_name, cpu_record=overlap, time=now()))
        return state_name
    attempt = case/("attempt-%02d" % (len(previous)+1))
    attempt.mkdir()
    for name in FILES:
        shutil.copyfile(case/name, attempt/name)
    if row["mode"] == "relax" and previous:
        restart = state.get("restart") or ready_restart(previous[-1])
        if restart:
            shutil.copyfile(restart, attempt/"POSCAR")
    active = dict(state="running", workdir=str(attempt), block=index, job=JOB,
                  time=now(), poscar_sha256=sha(attempt/"POSCAR"))
    save(attempt/"run.json",active)
    save(receipt,active)
    print(now(), row["id"], "started", str(attempt), flush=True)
    rc, stopped = execute(attempt,row["mode"],end)
    try:
        if rc:
            raise ValueError("mpirun exit code %s" % rc)
        summary = validate(attempt,row["mode"])
        if int(GPUS.search(summary["gpu_banner"]).group(1)) != 2:
            raise ValueError("VASP offloaded to unexpected device count")
        if "reference" in row:
            qualify(row, attempt, manifest)
        final = dict(active, state="accepted", finished=now(), **summary)
        cpu_overlap.finish(row,case,True)
    except (ValueError, KeyError, IndexError, OSError, ET.ParseError) as exc:
        reason = str(exc)
        restart = ready_restart(attempt) if row["mode"] == "relax" else ""
        recoverable = stopped or (restart and "ionic accuracy" in reason)
        status = "retry" if recoverable and len(previous)<2 else "failed"
        final = dict(active, state=status, error=reason, exit_code=rc, finished=now(), restart=restart)
        cpu_overlap.finish(row,case,False)
    save(receipt, final)
    save(attempt/"outcome.json", final)
    print(now(),row["id"], final["state"],final.get("error",""),flush=True)
    return final["state"]


def update_results(rows):
    records = []
    for row in rows:
        state = read(ROOT/"cases"/row["id"]/"state.json")
        if state.get("state") == "accepted" and row["split"] != "control":
            records.append(dict(row, **{"config_id":"gpu-dft-20261204/" + row["id"],
                                        "workdir":state["workdir"],"job":state["job"],
                                        "vasp_xml_sha256":state["vasp_xml_sha256"]}))
    target = ROOT/"results.jsonl"
    save_text(target, "".join(json.dumps(r,sort_keys=True)+"\n" for r in records))
    return records


def main(index):
    if not JOB.isdigit() or checked(["id","-un"]) != "u2626":
        raise RuntimeError("Expected u2626 GPU allocation")
    lock = (ROOT/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest = read(ROOT/"manifest.json")
    if sha(Path(os.environ["VASP"])) != manifest["gpu_binary_sha256"]:
        raise RuntimeError("Unexpected VASP executable")
    end = deadline()
    save(ROOT/("allocation-"+JOB+".json"),dict(index=index, job=JOB, start=now(), gpu=device(),
                                               hostname=os.uname().nodename, end_epoch=end))
    signal.signal(signal.SIGUSR1,drain)
    rows = manifest["rows"]
    if rows[0]["split"] != "control":
        raise ValueError("Missing mandatory GPU control")
    consecutive_failures = 0
    for row in rows:
        if DRAIN or end-time.time() < 420:
            break
        before = read(ROOT/"cases"/row["id"]/"state.json").get("state")
        result = run_case(row,manifest,end,index)
        if "reference" in row and result != "accepted":
            if result == "retry":
                break
            raise RuntimeError("GPU qualification unsuccessful; see control state")
        if before != "accepted" and result == "accepted":
            update_results(rows)
            consecutive_failures = 0
        elif before != "failed" and result == "failed":
            consecutive_failures += 1
            if consecutive_failures >= 3:
                raise RuntimeError("Three consecutive VASP failures; see case outcomes")
    states = {r["id"]:read(ROOT/"cases"/r["id"]/"state.json").get("state","waiting") for r in rows}
    pending = [name for name,status in states.items() if status not in ("accepted","cpu_owned","failed")]
    save(ROOT/("block-"+JOB+".json"), dict(job=JOB, index=index, states=states, pending=pending, time=now()))
    if pending and index < MAX_BLOCKS:
        subprocess.run([sys.executable, str(ROOT/"submit.py"), str(index+1), JOB], cwd=ROOT,check=True)
    records = update_results(rows)
    if records:
        output = ROOT/"exports"/sha(ROOT/"results.jsonl")[:16]
        if not output.exists():
            export(ROOT/"results.jsonl",output)


if __name__ == "__main__":
    main(int(sys.argv[1]))
