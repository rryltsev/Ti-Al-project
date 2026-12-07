"""Check each frame of the second beta relaxation and compare both trajectories."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
from ase.build import bulk
from ase.geometry import find_mic
from ase.io import read

HOME = Path("/misc/home6/u2626")
ROOT = HOME / "tialzr-gpu-dft-20261205-normal60-01"
FIRST = HOME / "tialzr-analysis-beta-bcc-Ti30Al8Zr16-21050606"
OUT = Path(__file__).resolve().parent
CASE = ROOT / "cases/beta_bcc_Ti40Al8Zr6"
ATTEMPT = CASE / "attempt-01"
sys.path.insert(0, str(FIRST))
from analyze import geometry, acna, mic_vectors
from export_labels import prior_membership
from validate import GPUS, geometry_sha, outcar_steps, poscar_header, sha, xml_steps


def check_frames(case, symbols, frames, params):
    attempt = case / "attempt-01"
    steps, ionic = outcar_steps(attempt/"OUTCAR",len(symbols))
    assert symbols==poscar_header(attempt/"POSCAR")==poscar_header(attempt/"CONTCAR")
    assert Counter(symbols)=={"Ti":40,"Al":8,"Zr":6}
    assert len(frames)==len(steps)==int(params["NSW"])==60 and not ionic
    assert params["IALGO"]=="38" and params["ISIF"]=="3" and float(params["EDIFF"])==1e-6
    with (attempt/"vasp.log").open(errors="replace") as f:
        assert int(GPUS.search("".join(f.readline() for _ in range(180)))[1])==2
    components=((0,0),(1,1),(2,2),(0,1),(1,2),(2,0))
    mismatch=np.zeros(3)
    for idx,(s,f) in enumerate(zip(steps,frames),1):
        assert s["ediff"] and f["scf_steps"]<=int(params["NELM"]), idx
        de=abs(f["toten"]-s["toten"])
        df=np.max(abs(np.array(f["forces"])-s["forces"]))
        ds=max(abs(f["stress"][a][b]-value)
               for (i,j),value in zip(components,s["stress"]) for a,b in ((i,j),(j,i)))
        assert de<=2e-5 and df<=2e-5 and ds<=1e-3, (idx,de,df,ds)
        mismatch=np.maximum(mismatch,(de,df,ds))
    for name, frame in (("POSCAR",frames[0]),("CONTCAR",frames[-1])):
        atoms=read(attempt/name)
        assert np.max(abs(atoms.cell.array-frame["cell"]))<1e-6
        _, d=find_mic(atoms.positions-np.array(frame["positions"])@frame["cell"],atoms.cell,pbc=True)
        assert max(d)<1e-6
    return mismatch


def compare_plot(first, second, candidates):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":"#20303b",
                         "xtick.color":"#354652","ytick.color":"#354652"})
    cols=("#146684","#b24b27")
    names=("Ti₃₀Al₈Zr₁₆","Ti₄₀Al₈Zr₆")
    fig, axes=plt.subplots(4,1,sharex=True,figsize=(10.4,8.5),height_ratios=(1.35,1,1,1),layout="constrained")
    fig.suptitle("Две релаксации из β-BCC · VASP, ALGO = Normal",x=.105,ha="left",
                 fontsize=16,fontweight="bold",color="#182631")
    columns=("delta_TOTEN_meV_atom","force_max_eV_A","min_distance_A","bcc_sites")
    labels=("ΔTOTEN, мэВ/атом","Макс. сила, эВ/Å","Мин. расстояние, Å","BCC-окружения, атомов")
    for ax,key,label in zip(axes,columns,labels):
        for rows,color,name in zip((first,second),cols,names):
            y=np.array([float(r[key]) for r in rows])
            ax.plot(np.arange(1,len(y)+1),y,color=color,marker=".",ms=3.2,lw=1.7,label=name)
            if rows is second:
                ax.scatter(candidates,y[np.array(candidates)-1],s=32,facecolor="white",
                           edgecolor=color,linewidth=1.25,zorder=3)
        ax.set_ylabel(label)
        ax.set_xlim(-.5,61.5)
        ax.grid(axis="y",color="#e0e8ec",linewidth=.8)
    axes[0].legend(loc="upper right",frameon=False,ncol=2)
    axes[0].text(.99,.76,"Отсчёт от шага 1 каждого состава",transform=axes[0].transAxes,
                 ha="right",va="top",color="#405563",fontsize=10)
    axes[1].axhline(.02,color="#6a7177",ls="--",lw=1)
    axes[1].text(.98,.91,"Пунктир — порог 0,020 эВ/Å",transform=axes[1].transAxes,
                 ha="right",va="top",color="#424d55",fontsize=9)
    axes[-1].set_ylim(-1,57)
    axes[-1].yaxis.set_major_locator(MultipleLocator(12))
    axes[-1].xaxis.set_major_locator(MultipleLocator(10))
    axes[-1].set_xlabel("Ионный шаг   ·   ○ кандидат в тест Ti₄₀Al₈Zr₆")
    fig.savefig(OUT/"bcc_relaxation_comparison.png",dpi=180,facecolor="white")


def evidence_against_existing(beta):
    groups,parents,_,seen=prior_membership(ROOT/"frozen_v2.csv")
    assert groups.get(beta["split_group"],"test")==parents.get(beta["parent_group"],"test")=="test"
    other=HOME/"tialzr-gpu-dft-20261205-followup-01"
    for run in (ROOT, other):
        for row in json.loads((run/"manifest.json").read_text())["rows"]:
            if row["id"]==beta["id"] or row["counts"]!=beta["counts"]:
                continue
            assert row["split"]==beta["split"]
            case=run/"cases"/row["id"]
            atoms=read(case/"POSCAR")
            initial=geometry_sha(atoms.get_chemical_symbols(),atoms.cell,atoms.get_scaled_positions())
            seen[initial].append({"split":row["split"],"config_id":row["id"]+"/POSCAR"})
            state=case/"state.json"
            if state.is_file():
                info=json.loads(state.read_text())
                if info["state"]=="accepted":
                    xml=Path(info["workdir"])/"vasprun.xml"
                    assert sha(xml)==info["vasp_xml_sha256"]
                    _,el,frames=xml_steps(xml)
                    for f in frames:
                        key=geometry_sha(el,f["cell"],f["positions"])
                        seen[key].append({"split":row["split"],"config_id":row["id"]+"/vasprun.xml"})
                    yield (row["id"],len(frames),el,frames[-1]),seen
    yield None,seen


def main():
    state=json.loads((CASE/"state.json").read_text())
    assert state["job"]=="21050606" and state["state"]=="ionic_unconverged" and state["exit_code"]==0
    beta=next(r for r in json.loads((ROOT/"manifest.json").read_text())["rows"] if r["id"]==CASE.name)
    assert beta["split"]=="test" and beta["split_group"]==beta["parent_group"]=="alpha_beta_40_8_6"
    for proto in ("bcc","fcc","hcp"):
        crystal=bulk("Ti",proto,a=3.25)*(5,5,5)
        vector,dist=mic_vectors(crystal.positions,crystal.cell)
        np.fill_diagonal(dist,np.inf)
        assert acna(vector,dist)=={proto:len(crystal)}
    params,symbols,frames=xml_steps(ATTEMPT/"vasprun.xml")
    mismatch=check_frames(CASE,symbols,frames,params)
    for counterpart,source_index in evidence_against_existing(beta):
        if counterpart:
            name,n,el,f=counterpart
            g,_=geometry(f,el)
            print("HCP_REFERENCE",name,n,f["toten"],g["min_distance_A"],g["closest_pair"],g["force_max_eV_A"],g["hcp_sites"])
    print("E_F_STRESS_OUTCAR_XML",mismatch.tolist())
    print("SHA256_XML",sha(ATTEMPT/"vasprun.xml"))
    with (FIRST/"ionic_steps.csv").open(newline="") as f:
        first=list(csv.DictReader(f))
    assert len(first)==60 and [int(r["step"]) for r in first]==list(range(1,61))
    rows=[]
    used={r["geometry_sha256"] for r in first}
    collisions=[]
    neighbor_indices=None
    for idx, f in enumerate(frames,1):
        g,first_neighbors=geometry(f,symbols,frames[0],neighbor_indices)
        if neighbor_indices is None:
            neighbor_indices=first_neighbors
        key=geometry_sha(symbols,f["cell"],f["positions"])
        assert key not in used
        used.add(key)
        if key in source_index:
            collisions.append((idx,[(r["split"],r["config_id"]) for r in source_index[key]]))
        rows.append(dict(step=idx,TOTEN_eV=f["toten"],E_sigma0_eV=f["sigma0"],
                         delta_TOTEN_meV_atom=1000*(f["toten"]-frames[0]["toten"])/len(symbols),
                         scf_steps=f["scf_steps"],electronic_converged=True,ionic_converged=False,
                         split=beta["split"],split_group=beta["split_group"],
                         **g,geometry_sha256=key))
    closest=min(rows,key=lambda r:r["min_distance_A"])
    smallest_force=min(rows,key=lambda r:r["force_max_eV_A"])
    candidates=sorted({1,closest["step"],smallest_force["step"],len(rows)})
    assert len(candidates)==4 and not collisions
    for row in rows:
        row["candidate"]=int(row["step"] in candidates)
    with (OUT/"ionic_steps.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    compare_plot(first,rows,candidates)
    print("CANDIDATES",candidates,"COLLISIONS",collisions)
    for label, data in (("Ti30",first),("Ti40",rows)):
        print("SAMPLE",label)
        for key in ("delta_TOTEN_meV_atom","force_max_eV_A","min_distance_A","volume_a3_atom","pressure_GPa",
                    "bcc_sites","hcp_sites","fcc_sites","nonaffine_rms_A","original_eight_nn_retained"):
            mn=min(data,key=lambda r:float(r[key])); mx=max(data,key=lambda r:float(r[key]))
            print(key,"start",data[0][key],"min",mn["step"],mn[key],"max",mx["step"],mx[key],"last",data[-1][key])
        delta=np.diff([float(r["delta_TOTEN_meV_atom"]) for r in data])
        print("ENERGY_DELTAS",label,"number_positive",int((delta>0).sum()),"max",float(max(delta)),
              "step_40_to_60",sum(delta[39:]))
    f=frames[closest["step"]-1]
    pair=[closest["closest_i"]-1,closest["closest_j"]-1]
    _,d=find_mic((np.array(frames[-1]["positions"][pair[0]])-np.array(frames[-1]["positions"][pair[1]]))@frames[-1]["cell"],
                 frames[-1]["cell"],pbc=True)
    print("CLOSEST_PAIR",closest["step"],closest["closest_pair"],pair,closest["min_distance_A"],
          np.linalg.norm(np.array(f["forces"])[pair],axis=1),float(d))


if __name__=="__main__":
    main()
