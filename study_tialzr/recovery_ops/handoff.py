"""Hand off the one u2626 project dispatcher; never cancels scientific jobs."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import re
import socket
import subprocess as sp
import sys
import time


base = Path("/misc/home6/u2626/sacred_anchor_dataset")
root = base / "dft_pipline_stage/dft_calculations_fast"
ops = base / "logs/tialzr_recovery_20261202"
old_script = base / "logs/tialzr_priority_20261201/dft_batcher_tialzr.sh"
old_sha = "a4555948eeb764447afa2eb88a815844155f7b4b19044e4db3012e6cd690a750"
new_script = ops / "dispatcher.sh"
phase = ""
if sys.argv[1:] == ["--control-slot"]:
    phase = ".control-slot"
    old_script = new_script
    old_sha = "1040a4b7ae73b761774191fe1533ebbf35a040ef80012591be82c776f6197bab"
    new_script = ops / "dispatcher_control_slot.sh"
elif sys.argv[1:]:
    raise ValueError("Unknown action")


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def out(*args, **opts):
    return sp.check_output(args, universal_newlines=True, timeout=40, **opts).strip()


def now():
    return datetime.datetime.now().astimezone().isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, record):
    path = ops / name
    tmp = ops / (name + ".tmp." + str(os.getpid()))
    tmp.write_text(json.dumps(record, ensure_ascii=True, indent=2) + "\n")
    os.replace(str(tmp), str(path))


def queue():
    lines = out("squeue", "-h", "-u", "u2626", "-o", "%i|%j|%T|%Z|%N|%r").splitlines()
    return {f[0]: f for f in (line.split("|") for line in lines)}


def info(job):
    output = out("scontrol", "show", "job", "-o", job)
    return dict(re.findall(r"(?:^| )([A-Za-z][A-Za-z0-9:/]*)=([^ ]*)", output))


def check_manager(job, script):
    details = info(job)
    check(details.get("UserId", "").startswith("u2626(") and
          details.get("WorkDir") == str(base) and details.get("JobName") == "dft_batcher_fast" and
          details.get("Partition") == "debug" and details.get("Command") == str(script),
          "Unexpected dispatcher identity for " + job)
    return details


def preflight():
    check(out("id", "-un") == "u2626" and Path.cwd().resolve() == base, "Account or cwd mismatch")
    check(Path(__file__).resolve().parent == ops, "Wrong staged directory")
    check("intelmpi/intel64" in os.environ.get("LOADEDMODULES", "").split(":"),
          "Login submission environment missing intelmpi/intel64")
    check(sha(old_script) == old_sha, "Old dispatcher on disk changed")
    out("bash", "-n", str(new_script))
    expected = json.loads((ops / "expected_inputs.json").read_text())
    states = {}
    live = queue()
    for rel, data in expected.items():
        folder = root / rel
        check(all(sha(folder / filename) == digest for filename, digest in data["hashes"].items()),
              "Scientific input hash mismatch " + rel)
        states[rel] = (folder / ".status").read_text().strip()
        check(states[rel] == "FAILED", "Unexpected status for recovery " + rel)
        check(not any(Path(row[3]).resolve() == folder for row in live.values()), "Active job " + rel)
        check(not any((folder / name).exists() for name in ("OUTCAR", "vasprun.xml", "STOPCAR")),
              "Prior scientific output or STOPCAR requires inspection " + rel)
    canary = root / "sqs_mod/alpha_Ti_Al19Ti94Zr15"
    text = (canary / "run_vasp.sh").read_text()
    prologue = text.split("ckpt_vasp() {", 1)[0]
    ldd = out("/bin/sh", "-c", prologue + "\nldd /misc/home4/u2626/SOFT/vasp.6.6.1_grace/bin/vasp_std", cwd=str(canary))
    check("not found" not in ldd and re.search(r"libifport\.so\.5 => /opt/intel/[^\s]+", ldd),
          "Login-side VASP runtime unresolved")
    flags = [k for k in os.environ if k.startswith("SBATCH_")]
    check(not flags, "Unexpected sbatch options in caller environment " + repr(flags))
    save("prepared" + phase + ".json", {"timestamp": now(), "host": socket.gethostname(), "statuses": states,
                           "input_hashes": expected, "modules": os.environ.get("LOADEDMODULES", ""),
                           "libifport": [line.strip() for line in ldd.splitlines() if "libifport" in line],
                           "dispatcher_sha256": sha(new_script)})


def is_sleeping(job, details):
    host = details["BatchHost"]
    check(bool(re.fullmatch(r"[a-zA-Z0-9-]+", host)), "Invalid BatchHost")
    # The canonical controller writes Sleeping immediately before sleeping for 120 s.
    # Confirm a real sleeping child of this very batch shell on its allocated host.
    remote = """for pid in $(pgrep -u u2626 -x sleep); do
      parent=$(ps -o ppid= -p "$pid" | tr -d ' ')
      test -r "/proc/$parent/environ" || continue
      tr '\\000' '\\n' < "/proc/$parent/environ" | grep -qx "SLURM_JOB_ID=JOBNUMBER" || continue
      ps -o etimes=,args= -p "$pid"
    done""".replace("JOBNUMBER", job)
    result = out("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, remote)
    return any(re.fullmatch(r"\s*([0-9]+)\s+(?:/bin/)?sleep 120\s*", line) and
               int(line.strip().split()[0]) < 100 for line in result.splitlines())


def main():
    os.chdir(str(base))
    lock = ops / "handoff.ownership"
    lock.mkdir()
    try:
        transfer()
    finally:
        lock.rmdir()


def transfer():
    record = ops / ("manager.handoff" + phase + ".json")
    intent = "manager.submit.intent" + phase + ".json"
    if not record.exists():
        preflight()
        live = queue()
        managers = [j for j, row in live.items() if row[1] == "dft_batcher_fast" and row[3] == str(base)]
        check(len(managers) == 1, "Expected a single previous dispatcher: " + str(managers))
        old = managers[0]
        check_manager(old, old_script)
        check(not (ops / intent).exists(),
              "Uncertain dispatcher submission: reconcile via squeue/sacct before retry")
        save(intent, {"old": old, "time": now(), "sha": sha(new_script)})
        answer = out("sbatch", "--hold", "--dependency=afterany:" + old, "--export=ALL",
                     "--parsable", str(new_script))
        new = answer.split(";")[0]
        check(new.isdigit(), "Unrecognized sbatch response: " + answer)
        save(record.name, {"old": old, "new": new, "submitted": now(), "response": answer})
    state = json.loads(record.read_text())
    old, new = state["old"], state["new"]
    if state.get("released"):
        print(json.dumps(state))
        return
    p = check_manager(new, new_script)
    check(p["JobState"] == "PENDING" and p["Priority"] == "0", "Replacement must be held")
    for attempt in range(35):
        live = queue()
        controllers = {j for j,row in live.items() if row[1] == "dft_batcher_fast" and row[3] == str(base)}
        check(controllers <= {old, new}, "Unexpected controller handoff race: " + repr(controllers))
        if old not in live:
            break
        if live[old][2] == "RUNNING":
            previous = check_manager(old, old_script)
            if is_sleeping(old, previous):
                out("scancel", old)
                state["stop_requested"] = now()
                save(record.name, state)
                break
        time.sleep(4)
    for attempt in range(30):
        live = queue()
        if old not in live:
            break
        time.sleep(2)
    live = queue()
    controllers = {j for j,row in live.items() if row[1] == "dft_batcher_fast" and row[3] == str(base)}
    check(controllers == {new}, "Could not establish single dispatcher, replacement stays held")
    out("scontrol", "release", new)
    state["released"] = now()
    save(record.name, state)
    print(json.dumps(state))


if __name__ == "__main__":
    main()
