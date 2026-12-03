"""One-time u2626 queue change. All submissions are journalled before sbatch."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


project = Path("/home/u2626/_scratch2/sacred_anchor_dataset").resolve()
root = project / "dft_pipline_stage/dft_calculations_fast"
audit = project / "logs/tialzr_priority_20261201"
source = project / "dft_batcher_stage2.sh"
manager = audit / "dft_batcher_tialzr.sh"
official_sha = "970ce649ed7c67a13ee47da9556b7c55481e228f662327469dc5135b58963eab"
paths = [
    "sqs_mod/alpha_Ti_Al19Ti94Zr15",
    "sqs_mod/beta_Ti_Al15Ti93Zr20",
    "sqs_mod/alpha_Ti_Al6Ti114Zr8",
    "sqs_mod/beta_Ti_Al31Ti82Zr15",
    "strain/alpha_Ti_sqs_normal_-0.005_1302",
    "strain/beta_Ti_sqs_shear_0.02_1927",
    "strain/alpha_Ti_sqs_random_0.01_916",
    "strain/beta_Ti_sqs_volume_1.04_1669",
]


def now():
    return datetime.datetime.now().astimezone().isoformat()


def ensure(ok, message):
    if not ok:
        raise RuntimeError(message)


def cmd(args, cwd=None):
    p = subprocess.run(args, cwd=str(cwd or project), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError("{}: {}".format(" ".join(args), p.stderr.decode(errors="replace").strip()))
    return p.stdout.decode(errors="replace").strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name, value):
    p = audit / name
    temp = p.with_name(p.name + ".{}.tmp".format(os.getpid()))
    with temp.open("w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(temp), str(p))


def read_json(name):
    return json.loads((audit/name).read_text())


def exists(name):
    return (audit/name).exists()


def jobs():
    output = cmd(["squeue","-u","u2626","-h","-o","%i|%u|%P|%T|%j|%Z|%k|%Q|%E|%e|%r"])
    fields = "id user part state name dir comment priority dependency end reason".split()
    return [dict(zip(fields,line.split("|"))) for line in output.splitlines() if line]


def job(i):
    text = cmd(["scontrol","show","job","-o",str(i)])
    return dict(re.findall(r"(\w+)=(\S+)",text))


def our_cpu(r):
    return r["user"]=="u2626" and r["part"]=="apollo" and r["state"]=="PENDING" and str(r["dir"]).startswith(str(root)+"/")


def exact_cpu(j, rel):
    return (j.get("UserId","").startswith("u2626(") and j.get("Partition")=="apollo"
            and j.get("JobState")=="PENDING" and j.get("Account")=="imet-2026-2"
            and j.get("QOS")=="normal" and j.get("WorkDir")==str(root/rel)
            and not "gres/gpu=" in j.get("ReqTRES",""))


def assert_inputs():
    result = {}
    for rel in paths:
        d = root/rel
        ensure(d.resolve()==d and d.is_dir(), rel)
        params = (d/"INCAR").read_text()
        script = (d/"run_vasp.sh").read_text()
        for label,expr,text in [
            ("KPAR",r"^\s*KPAR\s*=\s*1\b",params),("NCORE",r"^\s*NCORE\s*=\s*2\b",params),
            ("NSW",r"^\s*NSW\s*=\s*0\b",params),("tasks",r"^#SBATCH\s+-n\s+16\b",script),
            ("allocation memory",r"^#SBATCH\s+--mem-per-cpu=4g\b",script),("partition",r"^#SBATCH\s+-p\s+apollo\b",script),
            ("VASP step",r"^srun\s+--ntasks=16\s+--cpus-per-task=1\s+--mem-per-cpu=4g\b",script),
        ]:
            ensure(re.search(expr,text,flags=re.M|re.I),rel+" "+label)
        poscar=(d/"POSCAR").read_text().splitlines()
        counts=dict(zip(poscar[5].split(),map(int,poscar[6].split())))
        ensure(set(counts)=={"Al","Ti","Zr"} and sum(counts.values())==128,rel+" composition")
        ensure(not (d/".status").exists() and not any((d/f).exists() for f in ("STOPCAR","OSZICAR","vasprun.xml","vaspout.h5","OUTCAR","WAVECAR"))
               and not list((d/"vaspout").glob("*.h5")),rel+" prior output or nonempty status")
        result[rel]=dict(elements=counts,hashes={n:digest(d/n) for n in ("POSCAR","POTCAR","KPOINTS","INCAR","run_vasp.sh")})
    return result


def prepare():
    ensure(digest(source)==official_sha,"canonical batcher SHA")
    shutil.copyfile(str(source),str(audit/"dft_batcher_stage2.original.sh"))
    code=source.read_text()
    old='local script_path=$(realpath "$0")'
    ensure(code.count(old)==1,"canonical restart anchor")
    code=code.replace(old,'local script_path="'+str(manager)+'"')
    old='local new_job=$(sbatch "${script_path}" 2>&1)'
    ensure(code.count(old)==1,"restart status anchor")
    code=code.replace(old,'local new_job\n    new_job=$(sbatch "${script_path}" 2>&1)')
    marker='    check_restart_timer\n'
    ensure(code.count(marker)==1,"manager loop anchor")
    restore='    if [ -f "'+str(audit/"nice_applied.json")+'" ] && [ ! -f "'+str(audit/"nice_restored.json")+'" ]; then\n        python3 -B "'+str(audit/"priority_cpu.py")+'" restore || log "Ti-Al-Zr nice restore deferred"\n    fi\n'
    code=code.replace(marker,marker+restore)
    ensure(re.search(r"^MAX_JOBS=100\b",code,re.M),"normal capacity 100")
    manager.write_text(code)
    cmd(["bash","-n",str(manager)])
    return digest(manager)


def controllers(current):
    return [r for r in current if r["name"]=="dft_batcher_fast" and r["user"]=="u2626" and r["part"]=="debug" and Path(r["dir"]).resolve()==project]


def submit(key, script, work, tag, kind):
    receipt="receipt_"+key+".json"
    intent="intent_"+key+".json"
    if exists(receipt):
        return read_json(receipt)["job"]
    if exists(intent):
        found=[r for r in jobs() if r["comment"]==tag and Path(r["dir"]).resolve()==work]
        ensure(len(found)==1,"Uncertain prior submission {}. Check sacct by Comment/WorkDir and never submit twice.".format(tag))
        iid=found[0]["id"]
    else:
        ensure(not [r for r in jobs() if r["comment"]==tag], "duplicate Slurm tag "+tag)
        write_json(intent,dict(time=now(),comment=tag,dir=str(work),script=str(script),sha256=digest(script),kind=kind))
        out=cmd(["sbatch","--parsable","--comment="+tag,str(script)],work)
        iid=out.split(";")[0]
        ensure(iid.isdigit(),"ambiguous sbatch: "+out)
    write_json(receipt,dict(job=iid,time=now(),comment=tag,dir=str(work),kind=kind))
    return iid


def restore():
    if exists("nice_restored.json") or not exists("nice_applied.json"):
        return
    selected={s["id"] for s in read_json("selected.json")}
    current={r["id"]:r for r in jobs()}
    if any(i in current and current[i]["state"]=="PENDING" for i in selected):
        return
    changed=[]
    for r in read_json("nice_applied.json"):
        i=r["id"]
        if i not in current or not our_cpu(current[i]):
            continue
        details=job(i)
        if exact_cpu(details,r["rel"]) and int(details["Nice"])==r["to"]:
            cmd(["scontrol","update","JobId="+i,"Nice="+str(r["original"])])
            changed.append(i)
    write_json("nice_restored.json",dict(time=now(),restored=changed,condition="no selected job pending"))


def run():
    ensure(cmd(["id","-un"])=="u2626", "account")
    ensure(not exists("complete.json"), "already applied")
    if not exists("before.json"):
        current=jobs()
        active=controllers(current)
        ensure(len(active)==1 and active[0]["state"]=="RUNNING","expected one current manager")
        current_mgr=job(active[0]["id"])
        ensure(current_mgr["WorkDir"]==str(project) and current_mgr["JobName"]=="dft_batcher_fast"
               and current_mgr["UserId"].startswith("u2626(") and current_mgr["Partition"]=="debug"
               and current_mgr["NumCPUs"]=="1","manager identity")
        end=datetime.datetime.strptime(current_mgr["EndTime"],"%Y-%m-%dT%H:%M:%S")
        ensure((end-datetime.datetime.now()).total_seconds()>7*60, "wait for self restart before handoff")
        inputs=assert_inputs()
        ensure(not any(r["dir"] in [str(root/k) for k in paths] for r in current),"target workdir already queued")
        pending=[]
        for r in current:
            if our_cpu(r):
                rel=str(Path(r["dir"]).relative_to(root))
                detail=job(r["id"])
                if not exact_cpu(detail,rel) or detail["Nice"]!="0":
                    continue
                syms=set((root/rel/"POSCAR").read_text().splitlines()[5].split())
                amount=5 if syms=={"Ti","Al","Zr"} and rel.startswith("defect/") else 20
                pending.append(dict(id=r["id"],rel=rel,to=amount,original=0,priority=detail["Priority"]))
        write_json("before.json",dict(time=now(),queue=current,manager=current_mgr,scientific_inputs=inputs,
                   nice_plan=pending,source_sha256=official_sha,variant_sha256=prepare()))
    before=read_json("before.json")
    iid=before["manager"]["JobId"]
    if not exists("manager_stopped.json"):
        live=controllers(jobs())
        if live:
            ensure(len(live)==1 and live[0]["id"]==iid and live[0]["state"]=="RUNNING","successor or manager state changed")
            check=job(iid)
            ensure(check.get("WorkDir")==str(project) and check.get("UserId","").startswith("u2626(")
                   and check.get("JobName")=="dft_batcher_fast" and check.get("Partition")=="debug","cancel identity")
            end=datetime.datetime.strptime(check["EndTime"],"%Y-%m-%dT%H:%M:%S")
            ensure((end-datetime.datetime.now()).total_seconds()>6*60,"manager is in the restart window")
            write_json("manager_stop_intent.json",dict(time=now(),id=iid))
            cmd(["scancel",iid])
            for _ in range(50):
                if not controllers(jobs()):
                    break
                time.sleep(1)
        ensure(not controllers(jobs()),"manager or its successor active")
        write_json("manager_stopped.json",dict(time=now(),id=iid))
    selected=[]
    for k,rel in enumerate(paths):
        work=root/rel
        status=work/".status"
        key="target_{}".format(k+1)
        tag="tialzr8-20261201-{}".format(k+1)
        if not exists("receipt_"+key+".json") and not exists("intent_"+key+".json"):
            ensure(not status.exists() and not any(r["dir"]==str(work) for r in jobs()),"concurrent submit "+rel)
        i=submit(key,work/"run_vasp.sh",work,tag,"CPU-DFT")
        if not status.exists():
            with status.open("x") as f:
                f.write("PENDING "+i+"\n")
                f.flush()
                os.fsync(f.fileno())
        ensure(status.read_text().strip() in ("PENDING "+i,"RUNNING "+i,"DONE"),"status conflict "+rel)
        selected.append(dict(id=i,path=rel,comment=tag))
    write_json("selected.json",selected)
    if not exists("receipt_manager.json"):
        peers=controllers(jobs())
        ensure(not peers or (exists("intent_manager.json") and all(r["comment"]=="tialzr8-20261201-manager" for r in peers)), "active successor already exists")
    new_manager=submit("manager",manager,project,"tialzr8-20261201-manager","controller-max100")
    changes=[]
    for r in before["nice_plan"]:
        i=r["id"]
        if not any(t["id"]==i and our_cpu(t) for t in jobs()):
            continue
        details=job(i)
        if not exact_cpu(details,r["rel"]):
            continue
        prior=int(details["Nice"])
        if prior==r["original"]:
            write_json("nice_intent_"+i+".json",r)
            cmd(["scontrol","update","JobId="+i,"Nice="+str(r["to"])])
            ensure(int(job(i)["Nice"])==r["to"],"Nice verification "+i)
        elif not (prior==r["to"] and exists("nice_intent_"+i+".json")):
            continue
        changes.append(r)
    write_json("nice_applied.json",changes)
    current=jobs()
    write_json("complete.json",dict(time=now(),selected=selected,manager=new_manager,nice_applied=changes,
               normal_capacity=100,one_time_extra=len(selected),queue=current))
    print("DONE",new_manager,selected,len(changes),flush=True)


if __name__=="__main__":
    audit.mkdir(exist_ok=True)
    lock=audit/"active-driver.lockdir"
    try:
        lock.mkdir()
    except FileExistsError:
        if sys.argv[1:]==["restore"]:
            raise SystemExit(0)
        raise SystemExit("Existing manager transaction: check owning PID before re-entry")
    try:
        (lock/"owner").write_text("{} {} {}\n".format(os.uname()[1],os.getpid(),now()))
        if sys.argv[1:] == ["restore"]:
            restore()
        elif sys.argv[1:] == ["apply"]:
            run()
        else:
            raise SystemExit("use apply or restore")
    finally:
        (lock/"owner").unlink()
        lock.rmdir()
