"""Assemble a separate immutable allocation from the pinned Normal run on UMT."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from ase import Atoms
from ase.io import read, write

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent/"tialzr-gpu-dft-20261205-normal60-01"
CPU = ROOT.parent/"sacred_anchor_dataset/dft_pipline_stage/dft_calculations_fast"
FILES = ("POSCAR","POTCAR","INCAR","KPOINTS")


def content(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def stage():
    assert ROOT == Path("/misc/home6/u2626/tialzr-gpu-dft-20261205-followup-01")
    assert subprocess.check_output(["id","-un"]).strip()==b"u2626" and not list(ROOT.glob("submission.*json"))
    prior = content(PARENT/"submission.01.receipt.json")
    assert prior["job_id"]=="21050606"
    selection = content(ROOT/"selection.json")
    assert selection["coverage_sha256"]["parent_manifest"]==digest(PARENT/"manifest.json")==prior["hashes"]["manifest.json"]
    for name in ("validate.py","progress.py","gpu-env.sh","frozen_v2.csv"):
        assert digest(PARENT/name)==prior["hashes"][name]
        shutil.copyfile(PARENT/name,ROOT/name)
    (ROOT/"monitor").mkdir(exist_ok=True)
    shutil.copyfile(PARENT/"monitor/status.sh",ROOT/"monitor/status.sh")
    from cpu_overlap import tags, verify_inputs
    from export_labels import prior_membership
    from validate import geometry_sha, read_attempt
    groups, parents, directories, geometries = prior_membership(ROOT/"frozen_v2.csv")
    manifest = content(PARENT/"manifest.json")
    original = {r["id"]:r for r in manifest["rows"]}
    original_hashes = {r["input_sha256"]["POSCAR"] for r in original.values()}
    original_sources = {r["source"] for r in original.values() if r["source"]}
    assert digest(Path(manifest["gpu_binary"]))==manifest["gpu_binary_sha256"]
    def previous(name, file):
        path = PARENT/"cases"/name/file
        assert digest(path)==original[name]["input_sha256"][file]
        return path
    control = original["cpu_gpu_control"]
    reference = Path(control["reference"])
    assert digest(reference/"vasprun.xml")==manifest["control_cpu_xml_sha256"]
    relax_template="gamma_L10_Ti29Al32Zr3"
    static_paw = previous(relax_template,"POTCAR")
    for r in original.values():
        if r["split"]!="control":
            assert groups.setdefault(r["split_group"],r["split"])==r["split"]
            assert parents.setdefault(r["parent_group"],r["split"])==r["split"]
    live = subprocess.check_output(["squeue","-h","-u","u2626","-o","%i|%T|%Z"],text=True)
    queued = {p:(j,s) for j,s,p in (line.split("|") for line in live.splitlines())}
    live_counts=set()
    for p in queued:
        path=Path(p)/"POSCAR"
        if path.is_file():
            atoms=read(path)
            if set(atoms.symbols)=={"Ti","Al","Zr"}:
                arr=np.array([atoms.symbols.count(e) for e in ("Ti","Al","Zr")])
                live_counts.add(tuple(arr//np.gcd.reduce(arr)))

    cache={}
    def strained(row, case):
        parent = row["parent_relax"]
        if parent not in cache:
            state=content(PARENT/"cases"/parent/"state.json")
            assert state["state"]=="accepted" and state["job"]=="21050606"
            summary, species, frames = read_attempt(Path(state["workdir"]),"relax")
            assert summary["vasp_xml_sha256"]==state["vasp_xml_sha256"]
            cache[parent]=(summary,species,frames[-1])
        summary,species,frame=cache[parent]
        f=row["factor"]
        mult = [f**(1/3)]*3 if row["strain_kind"]=="volume" else [f**(-1/3),f**(-1/3),f**(2/3)]
        base=np.array(frame["cell"])
        atoms=Atoms(symbols=species,cell=base*np.array(mult)[:,None],scaled_positions=frame["positions"],pbc=True)
        row["parent_job"]="21050606"
        row["parent_xml_sha256"]=summary["vasp_xml_sha256"]
        row["parent_geometry_sha256"]=summary["last_geometry_sha256"]
        assert np.isclose(atoms.get_volume()/np.linalg.det(base),np.prod(mult))
        write(case/"POSCAR",atoms,format="vasp",direct=True,vasp5=True)
        shutil.copyfile(previous(parent,"KPOINTS"),case/"KPOINTS")

    checks=[]
    seen=set()
    rows=[dict(control)]+selection["rows"]
    for row in rows:
        name=row["id"]
        case=ROOT/"cases"/name
        case.mkdir(parents=True,exist_ok=True)
        row.setdefault("source","")
        row.setdefault("split_group",row["group"])
        row.setdefault("parent_group",row["group"])
        if row["split"]=="control":
            for f in FILES:
                shutil.copyfile(previous(name,f),case/f)
        elif row["source"]:
            assert row["source"] not in original_sources
            src=CPU/row["source"]
            par,group,split=directories[row["source"]]
            assert (group,split)==(row["group"],row["split"])
            row["parent_group"]=par
            for f in ("POSCAR","POTCAR","KPOINTS"):
                shutil.copyfile(src/f,case/f)
            settings=(src/"INCAR").read_text()
            for tag,val in [("ALGO","Normal"),("NCORE","1")]:
                settings,n=re.subn(r"(?im)^([ \t]*"+tag+r"[ \t]*=[ \t]*)\w+",lambda m:m[1]+val,settings)
                assert n==1
            (case/"INCAR").write_text(settings)
            save(case/"source_hashes.json",{f:digest(src/f) for f in FILES})
            verify_inputs(src,case)
            row["staged_cpu_status"]=(src/".status").read_text().strip() if (src/".status").exists() else "unmarked"
            if str(src) in queued:
                row["cpu_job"]=queued[str(src)][0]
        else:
            if "parent_relax" in row:
                strained(row,case)
            else:
                pos=ROOT/row["poscar"]
                assert digest(pos)==row["sha256"]
                numbers=np.array([row["counts"][e] for e in ("Ti","Al","Zr")])
                assert tuple(numbers//np.gcd.reduce(numbers)) not in live_counts
                shutil.copyfile(pos,case/"POSCAR")
            assert (case/"POSCAR").read_text().splitlines()[5].split()==["Ti","Al","Zr"]
            shutil.copyfile(static_paw,case/"POTCAR")
            shutil.copyfile(previous(relax_template if row["mode"]=="relax" else control["id"],"INCAR"),case/"INCAR")
            if row["mode"]=="relax":
                shutil.copyfile(reference/"PRECALC",case/"PRECALC")
                jar=Path("/misc/home4/u2626/SOFT/kplib/k-pointGridGenerator")
                with (case/"kgrid.log").open("w") as log:
                    subprocess.run(["java","-DLATTICE_COLLECTIONS="+str(jar),"-Xms512m","-Xmx2048m",
                                    "-jar",str(jar/"GridGenerator.jar"),"./"],cwd=case,stdout=log,
                                   stderr=subprocess.STDOUT,check=True,timeout=180)
                assert "Generator version" in (case/"KPOINTS").read_text().splitlines()[0]
        atoms=read(case/"POSCAR")
        assert Counter(atoms.get_chemical_symbols())==row["counts"]
        paw=re.findall(rb"TITEL\s*=\s*PAW_PBE\s+(\S+)",(case/"POTCAR").read_bytes())
        assert paw==[{"Al":b"Al","Ti":b"Ti_pv","Zr":b"Zr_sv"}[e] for e in (case/"POSCAR").read_text().splitlines()[5].split()]
        ds=atoms.get_all_distances(mic=True)
        np.fill_diagonal(ds,np.inf)
        row["min_distance_A"]=float(ds.min())
        row["volume_A3_atom"]=atoms.get_volume()/len(atoms)
        assert row["min_distance_A"]>1.8 and 11<row["volume_A3_atom"]<28
        params=tags((case/"INCAR").read_text())
        assert params["ALGO"]=="NORMAL" and params["KPAR"]==params["NCORE"]=="1" and params["ENCUT"]=="520"
        assert (params["NSW"]=="0" if row["mode"]=="spe" else params["ISIF"]=="3" and params["IBRION"]=="2" and float(params["EDIFFG"])==-0.02)
        row["input_sha256"]={f:digest(case/f) for f in FILES}
        geom=geometry_sha(atoms.get_chemical_symbols(),atoms.cell,atoms.get_scaled_positions())
        assert geom not in seen
        seen.add(geom)
        row["initial_geometry_sha256"]=geom
        if row["split"]!="control":
            assert groups.setdefault(row["split_group"],row["split"])==row["split"]
            assert parents.setdefault(row["parent_group"],row["split"])==row["split"]
            assert row["input_sha256"]["POSCAR"] not in original_hashes
            if row["source"]:
                assert all(r["split"]==row["split"] for r in geometries.get(geom,[]))
            else:
                assert geom not in geometries
        checks.append(dict(id=name,mode=row["mode"],algo=params["ALGO"]))
    assert len(seen)==27
    manifest.update(rows=rows,previous_block=dict(job="21050606",workdir=str(PARENT),manifest_sha256=digest(PARENT/"manifest.json")),
                    block=dict(hours=20,gpus=2,gpu_type="A100",algo="Normal",report_interval_seconds=3600,
                               dependency="afterany:21050606",production_cases=26,controls=1,automatic_followups=0))
    save(ROOT/"manifest.json",manifest)
    save(ROOT/"preflight.json",dict(inputs_verified=len(rows),cases=checks,manifest_sha256=digest(ROOT/"manifest.json"),
                                    production_modes=dict(Counter(r["mode"] for r in rows[1:])),
                                    splits=dict(Counter(r["split"] for r in rows[1:])),live_queue_jobs=len(queued)))
    print("Verified",len(rows),"inputs",flush=True)


if __name__=="__main__":
    stage()
