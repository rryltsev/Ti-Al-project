"""Extract all labelled ionic steps for jobs 21050606/21052311, including controls."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile

HOME = Path("/misc/home6/u2626")
BLOCKS = {21050606: HOME/"tialzr-gpu-dft-20261205-normal60-01",
          21052311: HOME/"tialzr-gpu-dft-20261205-followup-01"}
sys.path.insert(0,str(BLOCKS[21050606]))
from export_labels import render
from validate import GPUS, geometry_sha, outcar_steps, poscar_header, require, sha, xml_steps


def load(path):
    return json.loads(path.read_bytes())


def selection(block):
    export = block/"exports"/sha(block/"results.jsonl")[:16]
    chosen = {}
    for source in [export,block/"exports/reviewed-bcc-20261206"]:
        if source.is_dir():
            summary = load(source/"summary.json")
            ledger = source/"membership.jsonl"
            require(sha(ledger)==summary["files"][ledger.name],"Increment ledger checksum mismatch")
            for line in ledger.read_bytes().splitlines():
                r = json.loads(line)
                if r["file"]:
                    key=(r["source_sha256"],int(r["source_step"]),r["geometry_sha256"])
                    require(key not in chosen,"Repeated selection")
                    chosen[key]=r["decision"]
    return chosen


def steps(row,state):
    path = Path(state["workdir"])
    require(state["job"] in {"21052311","21050606"},"Unknown source")
    for name,h in row["input_sha256"].items():
        require(sha(path/name) == h,"Input fingerprint changed: "+str(path/name))
    with (path/"vasp.log").open(errors="replace") as log:
        match = GPUS.search("".join(log.readline() for _ in range(180)))
        require(match and int(match[1]) == 2,"Two GPUs were expected")
    params,symbols,frames = xml_steps(path/"vasprun.xml")
    out,ionic = outcar_steps(path/"OUTCAR",len(symbols))
    require(symbols==poscar_header(path/"POSCAR") and dict(Counter(symbols))==row["counts"],"Species mismatch")
    require(len(frames)==len(out)>0 and int(params["IALGO"])==38 and float(params["EDIFF"])==1e-6,
            "Inconsistent frame count or electronic solver")
    h=sha(path/"vasprun.xml")
    require(state.get("vasp_xml_sha256",h)==h,"XML checksum mismatch")
    if row["mode"]=="relax":
        require(ionic == (state["state"]=="accepted"),"Case/OUTCAR ionic status mismatch")
    else:
        require(len(frames)==1 and int(params["NSW"])==0,"Unexpected multiple-step static")
    for f,o in zip(frames,out):
        df=max(abs(x-y) for a,b in zip(f["forces"],o["forces"]) for x,y in zip(a,b))
        ds=max(abs(f["stress"][a][b]-s) for (i,j),s in zip(((0,0),(1,1),(2,2),(0,1),(1,2),(2,0)),o["stress"])
               for a,b in ((i,j),(j,i)))
        require(abs(f["toten"]-o["toten"])<=2e-5 and df<=2e-5 and ds<=1e-3,"OUTCAR/XML disagree on E/F/stress")
        f["electronic_converged"] = bool(o["ediff"] and f["scf_steps"]<=int(params["NELM"]))
        f["geometry_sha256"]=geometry_sha(symbols,f["cell"],f["positions"])
    return symbols,frames,h,ionic


def export(directory):
    frames_path = directory/"production.extxyz"
    controls_path = directory/"controls.extxyz"
    cases=[]; ledger=[]; counts=Counter()
    with frames_path.open("w",newline="\n") as out, controls_path.open("w",newline="\n") as controls:
        for job,block in BLOCKS.items():
            receipt = load(block/"submission.01.receipt.json")
            manifest = block/"manifest.json"
            require(sha(manifest)==receipt["hashes"]["manifest.json"] and int(receipt["job_id"])==job,"Job mismatch")
            require(load(block/"reports/latest.json")["control"]=="accepted","Control failed")
            chosen=selection(block)
            for row in load(manifest)["rows"]:
                case_id=row["id"]
                case=block/"cases"/case_id
                control=row["split"]=="control"
                entry = dict(job=job,case_id=case_id,split=row["split"],mode=row["mode"],counts=row["counts"],
                             split_group=row["split_group"],parent_group=row["parent_group"],case_state="waiting",
                             all_frames=0,electronic_converged_frames=0,curated_frames=0)
                cases.append(entry)
                if not (case/"state.json").is_file():
                    require(not list(case.glob("attempt-*/OUTCAR")),"Unexpected unregistered attempt")
                    continue
                state=load(case/"state.json")
                attempts=list(case.glob("attempt-*/vasprun.xml"))
                require(attempts==[Path(state["workdir"])/"vasprun.xml"],"Unaccounted attempt")
                symbols,frames,h,ionic=steps(row,state)
                entry.update(source_xml_sha256=h,source_path=str(attempts[0]),case_state=state["state"],all_frames=len(frames))
                for idx,f in enumerate(frames,1):
                    gh=f["geometry_sha256"]; key=(h,idx,gh); approved=key in chosen
                    decision=chosen.pop(key) if approved else ("control" if control else "archive_only")
                    entry["curated_frames"]+=int(approved)
                    entry["electronic_converged_frames"]+=int(f["electronic_converged"])
                    meta=dict(config_id=f"{job}/{case_id}/{idx}",source_job=job,source_directory=case_id,
                              source_stage=row["mode"],source_step=idx,source_sha256=h,geometry_sha256=gh,
                              split=row["split"],parent_group=row["parent_group"],split_group=row["split_group"],
                              case_state=state["state"],domain=row.get("domain","control" if control else "unknown"),
                              electronic_converged=f["electronic_converged"],scf_steps=f["scf_steps"],
                              curated_decision=decision)
                    if row["mode"]=="relax":
                        meta.update(trajectory_ionic_converged=ionic,ionic_converged=bool(ionic and idx==len(frames)))
                    (controls if control else out).write(render(row,symbols,f,meta))
                    ledger.append(meta)
                    counts["control_frames" if control else "production_frames"]+=1
                    counts["curated_frames"]+=int(approved)
            require(not chosen,"Unmatched curated frames")
    (directory/"frames.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in ledger))
    (directory/"cases.json").write_text(json.dumps(cases,indent=2)+"\n")
    body=dict(counts=dict(counts),all_electronic_converged=all(r["electronic_converged"] for r in ledger),
              blocks={str(job):dict(case_states=dict(Counter(r["case_state"] for r in cases if r["job"]==job)),
                                     production_steps=sum(r["all_frames"] for r in cases if r["job"]==job and r["split"]!="control"),
                                     controls=sum(r["all_frames"] for r in cases if r["job"]==job and r["split"]=="control"),
                                     curated=sum(r["curated_frames"] for r in cases if r["job"]==job)) for job in BLOCKS},
              units=dict(energy="VASP TOTEN in eV",E_sigma0_eV="VASP extrapolated energy in eV",
                         forces="eV/Angstrom",stress="ASE sign convention, eV/Angstrom^3"),
              files={p.name:sha(p) for p in directory.iterdir() if p.is_file()})
    (directory/"archive_summary.json").write_text(json.dumps(body,indent=2)+"\n")
    archive=directory/"gpu_trajectories.zip"
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as out:
        for p in sorted(directory.iterdir()):
            if p!=archive: out.write(p,p.name)
    print(archive,sha(archive),body["counts"],flush=True)


if __name__=="__main__":
    if len(sys.argv)>1:
        directory=Path(sys.argv[1]); directory.mkdir(parents=True)
    else:
        directory=Path(tempfile.mkdtemp(prefix="tialzr-trajectory-export-"))
    export(directory)
