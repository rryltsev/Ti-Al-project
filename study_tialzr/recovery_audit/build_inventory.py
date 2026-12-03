"""Create CSV tables from read-only UMT snapshots. All times use Asia/Yekaterinburg."""
import collections
import csv
import json
from pathlib import Path

D = Path(__file__).resolve().parent
read = lambda name: json.loads((D / name).read_text(encoding="utf-8-sig"))
s = read("project_snapshot.json")
control = read("controller_outcomes.json")
inspection = read("inspector_outcomes.json")
cut = "2026-12-01T17:54:44"
direct = {item["id"]: item for item in s["direct"]}
marker_events = collections.defaultdict(list)
for line,time,rel,i,result in control["events"]:
    if i:
        marker_events[i].append(f"{line}: {time} {result}")
bydir = collections.defaultdict(list)
accounts = sorted(s["accounts"].values(), key=lambda r: (r["Submit"], int(r["JobID"])))
for r in accounts:
    if r["JobName"] in ("vasp_grace", "vasp_gpu"):
        bydir[r["dir"]].append(r["JobID"])


def decision(sigs, libs, allocation, seconds, step127, batch127):
    state = allocation.split()[0]
    if libs or "missing_library" in sigs:
        return "loader_libifport" if "libifport.so.5" in libs else "loader_other_library"
    if "symbol_loader" in sigs or "exec_failure" in sigs:
        return "launcher_error_in_log"
    if step127 or batch127:
        return "vasp_step_127_without_log_diagnosis" if step127 else "batch_127_without_log_diagnosis"
    if state == "OUT_OF_MEMORY" or "oom" in sigs:
        return "out_of_memory"
    if state == "TIMEOUT" or "timeout" in sigs:
        return "time_limit"
    if "hca" in sigs and not ({"vasp_banner", "scf_iteration", "ionic_energy"} & sigs):
        return "hca_no_scf_running" if state == "RUNNING" else "hca_no_scf_stopped" if state == "FAILED" else "hca_no_scf_review"
    if state == "FAILED" and ("signal_stop" in sigs or "code" in sigs and 71640 <= seconds <= 71760):
        return "scf_progress_then_stop_near_limit" if "scf_iteration" in sigs else "stop_signal"
    if {"vasp_fatal", "mpi_fatal"} & sigs:
        return "other_fatal_signature"
    if state == "FAILED":
        return "failed_cause_unresolved"
    if state == "CANCELLED":
        return "cancelled"
    if state in ("PENDING","RUNNING"):
        return state.lower()
    if "scf_failure" in sigs:
        return "electronic_convergence_warning"
    return "completed_accounting" if state == "COMPLETED" else "unresolved"


def write(name, rows):
    with (D / (name+".csv")).open("w", encoding="utf-8-sig", newline="") as fd:
        w = csv.DictWriter(fd, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


rows = []
all_by_id = {}
selected_columns = ["job","path","submit","start","end","partition","state","exit","derived","steps","class","evidence_strength","evidence","source","controller","controller_evidence","current_marker","latest_vasp_job"]
for r in accounts:
    i, rel, state = r["JobID"], r["dir"], r["State"]
    d = s["dirs"][rel]
    ls = s["logs"].get(i, [])
    steps = s["steps"].get(i, [])
    isvasp = r["JobName"] in ("vasp_grace","vasp_gpu")
    records = {k: (f["rel"], n, text) for f in ls for k,(n,text) in f["sig"].items()}
    sigs = set(records)
    libs = sorted({lib for f in ls for lib in f["libs"]})
    step127 = any(x["JobName"] == "vasp_std" and x["ExitCode"] == "127:0" for x in steps)
    batch127 = any(x["JobName"] == "batch" and x["ExitCode"] == "127:0" for x in steps)
    group = decision(sigs, libs, state, int(r["ElapsedRaw"]), step127, batch127)
    if group.startswith("loader_"):
        strength = "named_library_in_stdout_and_failed_vasp_step" if step127 else "named_library_in_stdout"
    elif step127:
        strength = "failed_vasp_step_confirmed_cause_unknown"
    elif batch127:
        strength = "batch_exit_only_cause_unknown"
    elif ls:
        strength = "retained_log_and_accounting"
    else:
        strength = "accounting_only"
    post = r["Submit"] >= cut
    if i in direct:
        source = "direct_priority_receipt"
        cite = "logs/tialzr_priority_20261201/selected.json#"+i
        manager = ""
    elif i in s["supervisor"]:
        manager, wd, _, num = s["supervisor"][i]
        assert wd == rel
        source = "controller_submission_log"
        cite = f"logs/batcher_fast/slurm_out/dft_batcher_fast_{manager}.out:{num}"
    else:
        source, manager, cite = "submitter_unestablished", "", ""
    relevant = ["missing_library", "symbol_loader", "exec_failure", "oom", "timeout", "hca", "signal_stop", "code","vasp_fatal","mpi_fatal","scf_failure","scf_iteration","ionic_energy","converged_ions"]
    evidence = [f"{k} {records[k][0]}:{records[k][1]} {records[k][2]}" for k in relevant if k in records]
    if not evidence:
        evidence = [f"sacct {r['JobID']} {state} allocation={r['ExitCode']} derived={r['DerivedExitCode']}"]
    if step127:
        evidence.insert(0, next(f"sacct {x['JobID']} vasp_std {x['State']} {x['ExitCode']}" for x in steps if x["JobName"]=="vasp_std" and x["ExitCode"]=="127:0"))
    if batch127:
        evidence.insert(0, next(f"sacct {x['JobID']} batch {x['State']} {x['ExitCode']}" for x in steps if x["JobName"]=="batch" and x["ExitCode"]=="127:0"))
    chain = bydir.get(rel,[])
    item = dict(job=i, path=rel, job_name=r["JobName"], submit=r["Submit"], start=r["Start"], end=r["End"],
                period="post" if post else "pre", source=source, controller=manager, controller_evidence=cite,
                partition=r["Partition"], nodes=r["NodeList"], state=state, exit=r["ExitCode"], derived=r["DerivedExitCode"],
                elapsed_s=r["ElapsedRaw"], limit_min=r["TimelimitRaw"], steps="; ".join(f"{x['JobID']} {x['JobName']} {x['State']} {x['ExitCode']}" for x in steps),
                **{"class":group}, evidence_strength=strength, libs="|".join(libs), scf_warning=int("scf_failure" in sigs), scf_iteration=int("scf_iteration" in sigs),
                ionic_energy=int("ionic_energy" in sigs), banner=int("vasp_banner" in sigs), log_files="|".join(f["rel"] for f in ls),
                evidence=" | ".join(evidence), marker_event=" | ".join(marker_events[i]), current_marker=d["status"],
                latest_vasp_job=chain[-1] if chain else "", next_vasp_job=(chain[chain.index(i)+1] if isvasp and i!=chain[-1] else ""))
    all_by_id[i]=item
    if isvasp:
        rows.append(item)

write("all_vasp_attempts", rows)
write("other_accounting", [all_by_id[r["JobID"]] for r in accounts if r["JobName"] not in ("vasp_grace","vasp_gpu")])
attention = [r for r in rows if r["class"] not in ("pending","running","completed_accounting") or r["scf_warning"] or
             (r["marker_event"] and ("without success flag" in r["marker_event"] or "no OUTCAR" in r["marker_event"]))]
write("affected_attempts",attention)
past = [{k:r[k] for k in selected_columns} for r in rows if r["period"]=="pre" and r["class"] in ("vasp_step_127_without_log_diagnosis","batch_127_without_log_diagnosis")]
assert len(past)==len({r["path"] for r in past})==76
write("past_exit_127",past)
write("direct_eight",[{k:r[k] for k in selected_columns} for r in rows if r["job"] in direct])
current = []
for rel,d in s["dirs"].items():
    ids = bydir.get(rel,[])
    latest = all_by_id[ids[-1]] if ids else {}
    marker = (d["status"].split()+[""])[0]
    markerjob = (d["status"].split()+["",""])[1]
    arts = d["artifacts"]
    insp = inspection["inspector"].get(rel, [])
    last = insp[-1] if insp else {}
    if last and last["job"].isdigit() and ids and int(last["job"])<=int(ids[-1]):
        last={}
    st = latest.get("state","")
    if marker in ("PENDING","RUNNING"):
        reconcile = "active_marker_matches_accounting" if markerjob in all_by_id and all_by_id[markerjob]["state"]==marker and markerjob==ids[-1] else "review_active_marker"
    elif marker=="FAILED":
        reconcile = "failed_latest_with_retained_log" if latest.get("log_files") else "failed_latest_no_log"
    elif not marker and last and "Ready for rerun." in last["actions"]:
        reconcile = "inspector_prepared_rerun_no_active_job"
    elif not marker and last and any("prepare" in action.lower() for action in last["actions"]):
        reconcile = "inspector_prepared_next_stage_no_active_job"
    elif not marker:
        reconcile = "no_marker_with_job_history" if ids else "no_marker_no_vasp_job_in_accounting"
    elif marker=="DONE":
        reconcile = "done_with_footer" if control["dirs"][rel]["footer"] else "done_no_current_footer"
    else:
        reconcile = "review_other_marker"
    keep = control["dirs"][rel]["archives"]
    current.append(dict(path=rel,marker=d["status"],marker_mtime=d["status_mtime"],reconciliation=reconcile,
                        n_vasp=len(ids),all_vasp_jobs=" ".join(ids),latest_job=latest.get("job",""),latest_state=st,latest_class=latest.get("class",""),
                        latest_submit=latest.get("submit",""),latest_end=latest.get("end",""),latest_stdout=latest.get("log_files",""),
                        latest_marker_event=latest.get("marker_event",""),inspector=(last.get("path","")+":"+str(last["line"]) if last else ""),
                        inspector_actions=" | ".join(last.get("actions",[])),outcar_bytes=arts.get("OUTCAR",[""])[0],
                        outcar_footer=int(control["dirs"][rel]["footer"]),h5_archive_names="|".join(keep),h5_archive_count=len(keep)))
write("directory_inventory",current)
write("current_failed", [r for r in current if r["marker"]=="FAILED"])
write("hca_no_scf",[{k:r[k] for k in selected_columns+["next_vasp_job"]} for r in rows if r["class"].startswith("hca_")])
rollup = dict(snapshot_start=s["start"],snapshot_end=s["end"],dir_count=len(current),vasp_count=len(rows),
              auxiliary_count=len(accounts)-len(rows), attention_count=len(attention), classes=dict(collections.Counter(r["class"] for r in rows)),
              reconciliation=dict(collections.Counter(r["reconciliation"] for r in current)),rollup_period=dict(collections.Counter(r["period"] for r in rows)),
              named_log_files=sum(len(x) for x in s["logs"].values()),supervisor_count=len(s["supervisor"]))
(D/"inventory_summary.json").write_text(json.dumps(rollup,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
assert len(all_by_id)==len(accounts) and len(current)==1213 and len(direct)==8 and all(i in all_by_id for i in s["logs"])
print(json.dumps(rollup,ensure_ascii=False,indent=2))
