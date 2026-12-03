"""Temporarily rank the control above the five older, still-eligible CPU jobs."""
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ops = Path(__file__).resolve().parent
root = ops.parent.parent / "dft_pipline_stage/dft_calculations_fast"
control = "21039064"
control_rel = "sqs_mod/alpha_Ti_Al19Ti94Zr15"
suffixes = {"21034612": 1906, "21035111": 1909, "21035136": 2540,
            "21035485": 2565, "21035486": 2577}


def now():
    return datetime.datetime.now().astimezone().isoformat()


def out(*args):
    return subprocess.check_output(args, universal_newlines=True, timeout=30).strip()


def save(name, record):
    target = ops / ("queue-priority." + name + ".json")
    tmp = target.with_name(target.name + ".tmp." + str(os.getpid()))
    tmp.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    os.replace(str(tmp), str(target))


def read(name):
    try:
        return json.loads((ops / ("queue-priority." + name + ".json")).read_text())
    except FileNotFoundError:
        return None


def fields(job, relative):
    if not out("squeue", "-u", "u2626", "-p", "apollo", "-h", "-o", "%i").splitlines().count(job):
        return None
    row = dict(re.findall(r"(?:^| )([A-Za-z][A-Za-z0-9:]*)=([^ ]*)",
                          out("scontrol", "show", "job", "-o", job)))
    if not (row["JobId"] == job and row["UserId"].startswith("u2626(") and
            row["Partition"] == "apollo" and row["WorkDir"] == str(root / relative)):
        raise ValueError("Slurm identity changed for " + job)
    return row


def rel(job):
    return "liquid/Ti14Al5Si_equilibrium_" + str(suffixes[job])


def apply():
    if read("apply-done") is not None:
        print(json.dumps(read("apply-done")))
        return
    if read("restore-intent") and not read("restore-receipt"):
        raise RuntimeError("Reconcile the existing Slurm restore intent before retrying")
    c = fields(control, control_rel)
    if not c or c["JobState"] != "PENDING" or c["Reason"] != "Priority":
        print("Control no longer waiting for priority", c and c["JobState"])
        return
    plan = {}
    for job in sorted(suffixes):
        row = fields(job, rel(job))
        if (row and row["JobState"] == "PENDING" and row["Reason"] in ("Priority", "Resources") and
                row["SubmitTime"] < c["SubmitTime"] and int(row["Priority"]) >= int(c["Priority"])):
            nice = int(row["Nice"])
            plan[job] = {"workdir": row["WorkDir"], "old": nice, "priority_before": row["Priority"],
                         "temporary": nice + int(row["Priority"]) - int(c["Priority"]) + 1}
    if not plan:
        print("No eligible older jobs still ahead of control")
        return
    if not read("restore-receipt"):
        save("plan", {"time": now(), "control": control, "jobs": plan})
        save("restore-intent", {"time": now(), "control": control})
        answer = out("sbatch", "--parsable", "--job-name=tialzr_restore_nice", "--partition=debug",
                     "--time=00:06:00", "--ntasks=1", "--mem=128M", "--dependency=after:" + control,
                     "--chdir=" + str(ops), "--output=" + str(ops / "restore-nice-%j.log"),
                     "--wrap=exec /usr/bin/python3 -B " + str(Path(__file__).resolve()) + " restore")
        helper = answer.split(";")[0]
        if not helper.isdigit():
            raise RuntimeError("Unrecognized restore job response " + answer)
        save("restore-receipt", {"time": now(), "job": helper, "dependency": "after:" + control})
    for job, entry in sorted(read("plan")["jobs"].items()):
        c = fields(control, control_rel)
        if not c or c["JobState"] != "PENDING":
            break
        row = fields(job, rel(job))
        if (not row or row["JobState"] != "PENDING" or row["Reason"] not in ("Priority", "Resources") or
                int(row["Nice"]) != entry["old"] or int(row["Priority"]) < int(c["Priority"])):
            continue
        save("intent-" + job, dict(entry, time=now()))
        out("scontrol", "update", "JobId=" + job, "Nice=" + str(entry["temporary"]))
        after = fields(job, rel(job))
        if after:
            save("applied-" + job, {"time": now(), "nice": after["Nice"],
                                    "priority": after["Priority"], "state": after["JobState"]})
    rows = {j: fields(j, rel(j)) for j in plan}
    report = {"time": now(), "restore_job": read("restore-receipt")["job"],
              "control": fields(control, control_rel), "jobs": {
                  j: None if not v else {k: v[k] for k in ("JobState", "Reason", "Nice", "Priority")}
                  for j,v in rows.items()}}
    save("apply-done", report)
    print(json.dumps({"time": report["time"], "restore_job": report["restore_job"],
                      "control_priority": (report["control"] or {}).get("Priority"),
                      "jobs": report["jobs"]}))


def restore():
    # Wait briefly if the control started halfway through the finite update loop.
    for tick in range(36):
        if read("apply-done"):
            break
        time.sleep(3)
    c = fields(control, control_rel)
    if c and c["JobState"] == "PENDING":
        raise RuntimeError("Control still pending, defer restore")
    updates = {}
    for job in sorted(suffixes):
        entry = read("intent-" + job)
        if not entry:
            continue
        row = fields(job, rel(job))
        if not row:
            updates[job] = "left queue"
        elif int(row["Nice"]) == entry["temporary"]:
            out("scontrol", "update", "JobId=" + job, "Nice=" + str(entry["old"]))
            latest = fields(job, rel(job))
            if latest and int(latest["Nice"]) != entry["old"]:
                raise RuntimeError("Restore not confirmed for " + job)
            updates[job] = latest["Nice"] if latest else "left queue"
        else:
            updates[job] = "current nice " + row["Nice"]
    record = {"time": now(), "jobs": updates}
    save("restored", record)
    print(json.dumps(record))


if __name__ == "__main__":
    if out("id", "-un") != "u2626" or (ops / "receipt.21037058").read_text().strip() != control:
        raise RuntimeError("Wrong recovery context")
    {"apply": apply, "restore": restore}[sys.argv[1]]()
