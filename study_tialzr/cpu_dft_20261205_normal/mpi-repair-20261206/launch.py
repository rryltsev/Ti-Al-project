"""Check SCF startup and validate one CPU SPE assigned by the project dispatcher."""
from datetime import datetime
import getpass
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from validate import read_attempt

VASP = "/misc/home4/u2626/SOFT/vasp.6.6.1_grace/bin/vasp_std"
DEADLINE_SECONDS = 1800
SCF = re.compile(rb"(?m)^\s*DAV:\s*1\s+\S+\s+\S+")
MPI_LAYOUT = re.compile(rb"running\s+(\d+)\s+mpi-ranks,\s+on\s+(\d+)\s+nodes?", re.I)
STOP = False


def atomic(path, text):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_text(text)
    os.replace(temp,path)


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def drain(sig, frame):
    global STOP
    STOP = True


def stop_step(step):
    if step.poll() is not None:
        return
    step.terminate()
    try:
        step.wait(timeout=25)
    except subprocess.TimeoutExpired:
        step.kill()
        step.wait()


def verified_launcher(dependencies):
    mpi = Path(os.environ["I_MPI_ROOT"])/"intel64"
    probe = Path(__file__).resolve().with_name("check_mpi")
    for linked in (dependencies, subprocess.check_output(["ldd",str(probe)],text=True)):
        resolved = re.search(r"libmpi\.so\.12 => (\S+)",linked)
        if not resolved or not (mpi/"lib/release/libmpi.so.12").samefile(resolved[1]):
            raise ValueError("MPI probe and VASP must load the pinned Intel MPI library")
    srun = ["srun","--mpi=pmi2","--ntasks=16","--cpus-per-task=1","--mem-per-cpu=4G","--kill-on-bad-exit=1"]
    hydra = [str(mpi/"bin/mpiexec.hydra"),"-bootstrap","fork","-np","16"]
    for prefix, library in ((srun,"/usr/lib64/libpmi2.so"),(srun,"/usr/lib64/libpmi.so"),(hydra,None)):
        env = os.environ.copy()
        if library:
            if not Path(library).is_file():
                continue
            env["I_MPI_PMI_LIBRARY"] = library
        else:
            env.pop("I_MPI_PMI_LIBRARY",None)
        # Limit the Slurm probe step itself, so Slurm frees its ranks before
        # a fallback launcher is tested if MPI_Init hangs.
        probe_limit = ["--time=00:01:00"] if library else []
        result = subprocess.run([*prefix,*probe_limit,str(probe)],env=env,stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,text=True,timeout=150)
        print("MPI preflight",prefix[0],library,result.returncode,result.stdout[-1600:],flush=True)
        if result.returncode == 0 and result.stdout.splitlines().count("MPI world=16 local=16") == 1:
            return prefix,env
    raise ValueError("No launcher formed one 16-rank MPI world on the allocated node")


def execute(job, save):
    if getpass.getuser()!="u2626" or os.environ.get("SLURM_JOB_PARTITION")!="apollo":
        raise ValueError("Unexpected UMT account or partition")
    request = {key:os.environ.get(key) for key in ("SLURM_JOB_NUM_NODES","SLURM_NTASKS","SLURM_CPUS_PER_TASK")}
    if request!={"SLURM_JOB_NUM_NODES":"1","SLURM_NTASKS":"16","SLURM_CPUS_PER_TASK":"1"}:
        raise ValueError("Expected one node, 16 ranks and one CPU per rank: "+str(request))
    incar = (Path.cwd()/"INCAR").read_text()
    if re.findall(r"(?im)^\s*ALGO\s*=\s*(\w+)",incar)!=["Normal"] or re.findall(r"(?im)^\s*NSW\s*=\s*(\d+)",incar)!=["0"]:
        raise ValueError("Expected a prepared Normal SPE")
    dependencies = subprocess.check_output(["ldd",VASP],text=True,timeout=30)
    if "not found" in dependencies:
        raise ValueError("VASP shared libraries missing: "+str([x.strip() for x in dependencies.splitlines() if "not found" in x]))
    prefix,env=verified_launcher(dependencies)
    command=[*prefix,VASP]
    save(launcher=prefix,pmi_library=env.get("I_MPI_PMI_LIBRARY"))
    log=Path(f"slurm-{job}.out")
    started=time.monotonic()
    evidence=b""
    prepared=time.time()
    step=subprocess.Popen(command,env=env)
    try:
        with log.open("rb") as stream:
            while True:
                if evidence is not None:
                    evidence += stream.read(65536)
                    found=SCF.search(evidence)
                    layouts=MPI_LAYOUT.findall(evidence)
                    if layouts and layouts != [(b"16",b"1")]:
                        raise ValueError(f"Unexpected VASP MPI layout: {layouts}")
                    if found and layouts and re.search(rb"vasp\.\d+\.\d+",evidence,re.I):
                        output=Path("OUTCAR")
                        if output.exists() and output.stat().st_mtime >= prepared-1:
                            with output.open("rb") as out:
                                normal=re.search(rb"\bIALGO\s*=\s*38\b",out.read(4*1024*1024))
                        else:
                            normal=None
                        if normal:
                            save(state="scf_started",mpi_ranks=16,nodes=1,ialgo=38,
                                 node=os.environ.get("SLURM_JOB_NODELIST"),
                                 scf_start_seconds=round(time.monotonic()-started,1))
                            print("Verified VASP 16 MPI ranks, one node, IALGO=38 and DAV: 1",flush=True)
                            evidence=None
                    else:
                        evidence=evidence[-131072:]
                rc=step.poll()
                if rc is not None:
                    if rc:
                        raise ValueError(f"srun exit={rc}")
                    if evidence is not None:
                        raise ValueError("Missing VASP startup/SCF evidence")
                    break
                if STOP and not Path("STOPCAR").exists():
                    Path("STOPCAR").write_text("LABORT = .TRUE.\n")
                    if evidence is not None:
                        raise ValueError("Slurm stopped job before VASP started SCF")
                if evidence is not None and time.monotonic()-started>=DEADLINE_SECONDS:
                    raise TimeoutError("No VASP banner and first SCF iteration within 30 minutes")
                time.sleep(5)
    finally:
        stop_step(step)
    if any(Path(f).stat().st_mtime < prepared-1 for f in ("OUTCAR","vasprun.xml")):
        raise ValueError("VASP outputs predate this attempt")
    if not re.search(r"\bIALGO\s*=\s*38\b",Path("OUTCAR").read_text(errors="replace")):
        raise ValueError("Effective electronic algorithm differs from Normal")
    summary,_,_=read_attempt(Path.cwd(),"spe",gpu_run=False)
    return summary


def main():
    job=os.environ["SLURM_JOB_ID"]
    if not job.isdigit():
        raise ValueError("Invalid Slurm job ID")
    signal.signal(signal.SIGUSR1,drain)
    started=timestamp()
    receipt=Path(f"cpu-normal-{job}.json")
    record={"job":job,"workdir":str(Path.cwd()),"started":started}
    def save(**fields):
        record.update(fields)
        atomic(receipt,json.dumps(record,indent=2,allow_nan=False)+"\n")
    save(state="starting")
    try:
        summary=execute(job,save)
    except Exception as exc:
        save(state="failed",finished=timestamp(),reason=str(exc))
        print("CPU VASP failed:",exc,flush=True)
        status="FAILED"
    else:
        save(state="accepted",finished=timestamp(),summary=summary)
        status="DONE"
    marker=Path(".status")
    if marker.exists() and marker.read_text().strip() in (f"PENDING {job}",f"RUNNING {job}"):
        atomic(marker,status+"\n")
    return int(status!="DONE")


if __name__=="__main__":
    raise SystemExit(main())
