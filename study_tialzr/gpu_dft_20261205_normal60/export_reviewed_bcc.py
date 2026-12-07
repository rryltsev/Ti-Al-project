"""Export the eight explicitly reviewed frames from Slurm job 21050606 on UMT."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

RUN = Path("/misc/home6/u2626/tialzr-gpu-dft-20261205-normal60-01")
sys.path.insert(0, str(RUN))
from export_labels import KBAR_TO_EV_A3, prior_membership, render
from validate import GPUS, geometry_sha, outcar_steps, poscar_header, require, sha, xml_steps


REVIEWED = (
    ("beta_bcc_Ti30Al8Zr16", "train", "alpha_beta_30_8_16",
     "a92796d96df4afb5a1f5a085b6e65d5dbe2436327ac1193406835f7e3afbf4a4",
     {
         1: "93b9b2538cae380532c9046a8031b4726b176072b62a7c3a3b609a9d689dd6e6",
         21: "df852404e682801476be862334b2d4423d00858f0275fe6fae03bca0473d4e21",
         40: "07625dcc15690eebdffa8778d47fc1f442dca579674c1e08dde5110dc1915a54",
         60: "4ac3e57751c7b502e3bae4701a470d37b15e17cae3bab13b2e3587946d1d3caf",
     }),
    ("beta_bcc_Ti40Al8Zr6", "test", "alpha_beta_40_8_6",
     "81789cc191fedc4f9eb1bdadc23235fe03ea0719b1ee7d10f711721a252ce2f5",
     {
         1: "9193869c807a839c5d740dfc4e9e217ebfedd140e16f763da7ce046b48cafe74",
         12: "a87332af28f80ad5d219e3359c8884b714e0c0d153061bf603d2eeb0ddb4dea3",
         48: "3dd280f033e74ff8f13a5cafd670991e9a5b0a474c0b6dfa551377c329340857",
         60: "fa9fd8f7a889ab59f21f069e919d3d540cf07ce6653feb57a38f739fb76c350f",
     }),
)


def load(path):
    return json.loads(path.read_text())


def check_relaxation(row, xml_hash):
    case = RUN/"cases"/row["id"]
    attempt = case/"attempt-01"
    outcome = load(case/"state.json")
    require((outcome["job"],outcome["state"],outcome["exit_code"],Path(outcome["workdir"]))
            == ("21050606","ionic_unconverged",0,attempt), "Unexpected ionic outcome")
    require(outcome["poscar_sha256"] == row["input_sha256"]["POSCAR"], "Initial geometry differs")
    for name,digest in row["input_sha256"].items():
        require(sha(attempt/name)==digest,"VASP input differs from the submission manifest: "+name)
    require(sha(attempt/"vasprun.xml")==xml_hash,"XML differs from the scientific review")
    with (attempt/"vasp.log").open(errors="replace") as stream:
        devices = GPUS.search("".join(stream.readline() for _ in range(180)))
        require(devices is not None and int(devices[1])==2, "Expected dual A100 GPU run")
    params, symbols, frames = xml_steps(attempt/"vasprun.xml")
    out, ionic = outcar_steps(attempt/"OUTCAR",len(symbols))
    require(symbols==poscar_header(attempt/"POSCAR") and dict(Counter(symbols))==row["counts"],
            "Species or ordering mismatch")
    require(params["IALGO"]=="38" and params["ISIF"]=="3" and params["IBRION"]=="2"
            and float(params["EDIFF"])==1e-6 and len(frames)==len(out)==int(params["NSW"])==60 and not ionic,
            "Expected full 60-step Normal trajectory with unconverged ions")
    components=((0,0),(1,1),(2,2),(0,1),(1,2),(2,0))
    for i,(ref,f) in enumerate(zip(out,frames),1):
        require(ref["ediff"] and f["scf_steps"]<=int(params["NELM"]), f"Unconverged SCF at step {i}")
        df=max(abs(a-b) for x,y in zip(f["forces"],ref["forces"]) for a,b in zip(x,y))
        ds=max(abs(f["stress"][a][b]-s) for (u,v),s in zip(components,ref["stress"]) for a,b in ((u,v),(v,u)))
        require(abs(f["toten"]-ref["toten"])<=2e-5 and df<=2e-5 and ds<=1e-3,
                f"OUTCAR and XML labels disagree at step {i}")
    return attempt,symbols,frames


def verify_extxyz(file, expected):
    import numpy as np
    from ase.io import iread
    frames=list(iread(file,index=":",format="extxyz"))
    require(len(frames)==len(expected),"Wrong EXTXYZ frame count")
    for atoms,(metadata,symbols,raw) in zip(frames,expected):
        require(atoms.info["ionic_converged"] is False and atoms.info["electronic_converged"] is True,
                "EXTXYZ did not preserve Boolean convergence metadata")
        for field in ("config_id","split","split_group","parent_group","source_step"):
            require(atoms.info[field]==metadata[field],"Changed metadata: "+field)
        require(atoms.get_chemical_symbols()==symbols,"Changed atomic identities")
        # Geometry hashes are pinned to the original XML positions. Converting
        # Cartesian output back to reduced coordinates can perturb rounding ties.
        delta=atoms.get_scaled_positions()-np.asarray(raw["positions"])
        require(atoms.info["geometry_sha256"]==metadata["geometry_sha256"]
                and np.max(abs(atoms.cell.array-raw["cell"]))<1e-12 and np.max(abs(delta-np.rint(delta)))<1e-12,
                "EXTXYZ round trip altered the geometry")
        require(abs(atoms.get_potential_energy()-raw["toten"])<1e-9
                and abs(atoms.info["E_sigma0_eV"]-raw["sigma0"])<1e-9
                and np.max(abs(atoms.get_forces()-raw["forces"]))<1e-10
                and np.max(abs(atoms.get_stress(voigt=False)+np.asarray(raw["stress"])*KBAR_TO_EV_A3))<1e-8,
                "EXTXYZ round trip altered energy, forces or stress")


def export(target):
    receipt=load(RUN/"submission.01.receipt.json")
    require(receipt["job_id"]=="21050606","Unexpected parent allocation")
    for name in ("manifest.json","frozen_v2.csv","validate.py","export_labels.py"):
        require(sha(RUN/name)==receipt["hashes"][name],"Original campaign file changed: "+name)
    final=load(RUN/"reports/latest.json")
    require(final["event"]=="finished" and final["control"]=="accepted","Parent job is not qualified")
    parent_export=RUN/"exports"/sha(RUN/"results.jsonl")[:16]
    summary=load(parent_export/"summary.json")
    require(sha(RUN/"results.jsonl")==summary["source_manifest_sha256"],"Accepted-result manifest changed")
    for name,digest in summary["files"].items():
        require(sha(parent_export/name)==digest,"Parent export file changed: "+name)
    groups,parents,_,history=prior_membership(RUN/"frozen_v2.csv")
    original=[json.loads(l) for l in (parent_export/"membership.jsonl").read_text().splitlines()]
    previous={item["geometry_sha256"] for item in original}
    for item in original:
        for index,key in ((groups,"split_group"),(parents,"parent_group")):
            require(index.setdefault(item[key],item["split"])==item["split"],"Existing group split conflict")
    worklist={r["id"]:r for r in load(RUN/"manifest.json")["rows"]}
    pending=RUN.parent/"tialzr-gpu-dft-20261205-followup-01"
    next_receipt=load(pending/"submission.01.receipt.json")
    require(next_receipt["job_id"]=="21052311"
            and sha(pending/"manifest.json")==next_receipt["hashes"]["manifest.json"],"Follow-up manifest changed")
    review=[]
    expected={"train":[],"test":[]}
    with tempfile.TemporaryDirectory(prefix=".bcc-review-",dir=target.parent) as temporary:
        stage=Path(temporary)/"export"
        stage.mkdir()
        for case,split,group,xml_hash,selection in REVIEWED:
            row=worklist[case]
            require((row["split"],row["split_group"],row["parent_group"])==(split,group,group)
                    and groups[group]==parents[group]==split,"Review changes a frozen group")
            for later in load(pending/"manifest.json")["rows"]:
                if later["counts"]==row["counts"]:
                    require(later["split"]==split,"Follow-up includes this composition in another split")
            attempt,symbols,frames=check_relaxation(row,xml_hash)
            used={geometry_sha(symbols,f["cell"],f["positions"]) for f in frames}
            require(len(used)==60 and not used.intersection(previous) and not used.intersection(history),
                    "Reviewed trajectory overlaps an existing geometry")
            previous.update(used)
            for step,expected_hash in selection.items():
                frame=frames[step-1]
                require(geometry_sha(symbols,frame["cell"],frame["positions"])==expected_hash,
                        "Reviewed geometry changed")
                record=dict(config_id=f"gpu-dft-20261205-normal60/{case}/{step}@{expected_hash[:16]}",
                            geometry_sha256=expected_hash,split=split,split_group=group,parent_group=group,
                            source_protocol="december",source_stage="relax",source_directory=case,
                            source_sha256=xml_hash,source_step=step,source_job=21050606,
                            electronic_converged=True,ionic_converged=False,initial_topology="bcc",
                            domain="bulk_alloy",use_energy=1,use_virial=1)
                name=split+".extxyz"
                with (stage/name).open("a",encoding="utf-8",newline="\n") as stream:
                    stream.write(render(row,symbols,frame,record))
                expected[split].append((record,symbols,frame))
                review.append(dict(record,source=str(attempt/"vasprun.xml"),decision="add",file=name,
                                   frozen_matches=[],replaces=[]))
        for split,written in expected.items():
            verify_extxyz(stage/(split+".extxyz"),written)
        (stage/"membership.jsonl").write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in review))
        report=dict(job=21050606,verified_frames=len(review),counts=dict(Counter(r["split"] for r in review)),
                    normal_block_manifest_sha256=receipt["hashes"]["manifest.json"],
                    frozen_manifest_sha256=receipt["hashes"]["frozen_v2.csv"],
                    parent_export_summary_sha256=sha(parent_export/"summary.json"),
                    files={p.name:sha(p) for p in sorted(stage.iterdir())})
        (stage/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        require(not target.exists(),"Choose a fresh review directory")
        stage.rename(target)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target",type=Path)
    print(json.dumps(export(parser.parse_args().target),indent=2))
