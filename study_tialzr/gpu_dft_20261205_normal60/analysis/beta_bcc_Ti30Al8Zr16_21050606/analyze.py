"""Audit the 60 electronically converged trial geometries and plot their relaxation."""
import csv
from collections import Counter
from itertools import combinations_with_replacement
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
CASE = ROOT / "cases/beta_bcc_Ti30Al8Zr16"
ATTEMPT = CASE / "attempt-01"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from export_labels import prior_membership, select_indices
from validate import GPUS, geometry_sha, outcar_steps, poscar_header, require, sha, xml_steps


def mic_vectors(positions, cell):
    delta = positions[None, :, :] - positions[:, None, :]
    vectors, distances = find_mic(delta.reshape(-1, 3), cell, pbc=True)
    return vectors.reshape(*delta.shape), distances.reshape(delta.shape[:2])


def bond_graph(vectors, cutoff):
    distance = np.linalg.norm(vectors[:, None, :] - vectors[None, :, :], axis=-1)
    edges = distance < cutoff
    np.fill_diagonal(edges, False)
    codes = Counter()
    for i in range(len(vectors)):
        common = np.flatnonzero(edges[i])
        graph = edges[np.ix_(common, common)]
        nn = len(common)
        degree = graph.sum(axis=0)
        if nn == 4 and np.all(degree == 1):
            codes["421"] += 1
        elif nn == 4 and sorted(degree) == [0, 1, 1, 2]:
            codes["422"] += 1
        elif nn in (4, 6) and np.all(degree == 2):
            # The 444/666 bond graph must contain a single cycle.
            reached = {0}
            for _ in range(nn-1):
                reached.update(np.flatnonzero(graph[list(reached)].any(axis=0)))
            if len(reached) == nn:
                codes[str(nn)*3] += 1
    return codes


def acna(vectors, distances):
    result = []
    modifier = (1 + np.sqrt(2)) / 2
    for i, distances_i in enumerate(distances):
        order = np.argsort(distances_i)
        trial = distances_i[order]
        for n, proto in ((12, "close_packed"), (14, "bcc")):
            ref = trial[:n].copy()
            if n == 14:
                ref[:8] *= 2 / np.sqrt(3)
            cutoff = modifier * ref.mean()
            if not trial[n-1] < cutoff <= trial[n]:
                continue
            codes = bond_graph(vectors[i, order[:n]],cutoff)
            if proto=="bcc" and codes=={"666":8,"444":6}:
                result.append("bcc")
                break
            if n==12 and codes in ({"421":12},{"421":6,"422":6}):
                result.append("fcc" if codes["421"]==12 else "hcp")
                break
        else:
            result.append("other")
    return Counter(result)


def geometry(frame, symbols, origin=None, first_neighbors=None):
    cell=np.array(frame["cell"])
    fractional=np.array(frame["positions"])
    xyz=fractional @ cell
    vectors, distance=mic_vectors(xyz,cell)
    np.fill_diagonal(distance,np.inf)
    near=np.argsort(distance,axis=1)[:,:8]
    cna=acna(vectors,distance)
    i,j=np.unravel_index(np.argmin(distance),distance.shape)
    pair=np.array(symbols)
    pair_min={}
    for a,b in combinations_with_replacement(sorted(set(symbols)),2):
        pair_min[f"min_{a}_{b}_A"]=float(distance[np.ix_(pair==a,pair==b)].min())
    shifted, _ = find_mic((fractional - (origin["positions"] if origin else fractional)) @ cell, cell, pbc=True)
    shifted-=shifted.mean(axis=0)
    displacements=np.linalg.norm(shifted,axis=1)
    forces=np.linalg.norm(frame["forces"],axis=1)
    lattice=np.linalg.norm(cell,axis=1)
    angles=[np.degrees(np.arccos(np.clip(cell[i]@cell[j]/(lattice[i]*lattice[j]),-1,1)))
            for i,j in ((1,2),(0,2),(0,1))]
    stress=.1*np.array(frame["stress"])
    stretches=np.linalg.svd(np.linalg.solve(origin["cell"] if origin else cell,cell),compute_uv=False)
    retained=sum(sum(np.isin(x,y)) for x,y in zip(near,first_neighbors if first_neighbors is not None else near))
    return dict(
        volume_a3_atom=np.linalg.det(cell)/len(symbols), min_distance_A=float(distance[i,j]),
        closest_pair="-".join(sorted((symbols[i],symbols[j]))),closest_i=int(i)+1,closest_j=int(j)+1,
        force_max_eV_A=float(forces.max()),force_rms_eV_A=float(np.sqrt(np.mean(forces**2))),
        pressure_GPa=float(np.trace(stress)/3),max_shear_component_GPa=float(abs(stress[np.triu_indices(3,1)]).max()),
        a_A=lattice[0],b_A=lattice[1],c_A=lattice[2],alpha_deg=angles[0],beta_deg=angles[1],gamma_deg=angles[2],
        maximum_stretch=float(max(stretches)),minimum_stretch=float(min(stretches)),
        nonaffine_rms_A=float(np.sqrt(np.mean(displacements**2))),nonaffine_max_A=float(displacements.max()),
        original_eight_nn_retained=float(retained/near.size), bcc_sites=cna["bcc"], hcp_sites=cna["hcp"],
        fcc_sites=cna["fcc"], other_sites=cna["other"],**pair_min), near


def verify():
    state=json.loads((CASE/"state.json").read_text())
    params, symbols, frames=xml_steps(ATTEMPT/"vasprun.xml")
    reported, ionic=outcar_steps(ATTEMPT/"OUTCAR",len(symbols))
    # Verify per-frame labels independently of the whole-trajectory ionic status.
    assert state["job"]=="21050606" and state["state"]=="ionic_unconverged" and state["exit_code"]==0
    assert symbols==poscar_header(ATTEMPT/"POSCAR")==poscar_header(ATTEMPT/"CONTCAR")
    assert Counter(symbols)=={"Ti":30,"Al":8,"Zr":16}
    assert len(frames)==len(reported)==int(params["NSW"])==60 and not ionic
    assert params["IALGO"]=="38" and params["ISIF"]=="3" and float(params["EDIFF"])==1e-6
    assert int(GPUS.search((ATTEMPT/"vasp.log").read_text(errors="replace")[:12000])[1])==2
    keys=((0,0),(1,1),(2,2),(0,1),(1,2),(2,0))
    mismatch=np.zeros(3)
    for step,frame in zip(reported,frames):
        assert step["ediff"] and frame["scf_steps"]<=int(params["NELM"])
        de=abs(frame["toten"]-step["toten"])
        df=np.max(abs(np.array(frame["forces"])-step["forces"]))
        ds=max(abs(frame["stress"][a][b]-s) for (i,j),s in zip(keys,step["stress"]) for a,b in ((i,j),(j,i)))
        require(de<=2e-5 and df<=2e-5 and ds<=1e-3, "OUTCAR/XML labels disagree")
        mismatch=np.maximum(mismatch,(de,df,ds))
    pos=read(ATTEMPT/"POSCAR")
    end=read(ATTEMPT/"CONTCAR")
    for cell,frame in ((pos,frames[0]),(end,frames[-1])):
        assert np.max(abs(cell.cell.array-frame["cell"]))<1e-6
        _, d=find_mic(cell.positions-np.array(frame["positions"])@frame["cell"],cell.cell,pbc=True)
        assert d.max()<1e-6
    return frames,symbols,mismatch


def make_plot(rows,candidates):
    step=np.array([r["step"] for r in rows])
    def vals(key):
        return np.array([r[key] for r in rows])
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                          "axes.spines.right":False,"axes.labelcolor":"#182631",
                          "xtick.color":"#394b55","ytick.color":"#394b55","pdf.fonttype":42})
    fig, axs=plt.subplots(4,1,sharex=True,figsize=(10.1,9),height_ratios=(1.45,1,1,1),layout="constrained")
    fig.suptitle("Релаксация β-BCC Ti₃₀Al₈Zr₁₆ · VASP, 2 × A100",x=0.11,ha="left",fontsize=17,fontweight="bold",color="#182631")
    colors=["#126080","#9d481f","#237854","#574997"]
    metrics=["delta_TOTEN_meV_atom","force_max_eV_A","min_distance_A","volume_a3_atom"]
    labels=["ΔTOTEN, мэВ/атом","Макс. сила, эВ/Å","Мин. расстояние, Å","Объём, Å³/атом"]
    for ax,color,key,label in zip(axs,colors,metrics,labels):
        y=vals(key)
        ax.plot(step,y,color=color,marker=".",lw=1.6,ms=3.5)
        ax.grid(axis="y",color="#dce5ea",linewidth=.8)
        ax.set_ylabel(label)
        ax.set_xlim(-.5,61.5)
        for i in candidates:
            ax.axvline(i,color="#9ba9b2",ls=":",lw=.85,zorder=1)
        ax.scatter(candidates,y[np.array(candidates)-1],s=31,facecolor="white",edgecolor=color,lw=1.35,zorder=3)
    axs[0].text(.99,.94,"ΔTOTEN относительно шага 1",transform=axs[0].transAxes,ha="right",va="top",color="#304f60",fontsize=10)
    axs[1].axhline(.02,color="#747d80",ls="--",lw=1,label="Порог 0,020 эВ/Å")
    axs[1].legend(loc="upper right",frameon=False,fontsize=9)
    axs[-1].set_xlabel("Ионный шаг  ·  ○ кадр для выборки")
    axs[-1].xaxis.set_major_locator(MultipleLocator(10))
    fig.savefig(OUT/"relaxation.png",dpi=190,facecolor="white")


def main():
    # Confirm that the local-topology implementation separates ideal polymorphs.
    for proto in ("bcc","fcc","hcp"):
        crystal=bulk("Ti",proto,a=3.25)*(5,5,5)
        vector,d=mic_vectors(crystal.positions,crystal.cell)
        np.fill_diagonal(d,np.inf)
        assert acna(vector,d)=={proto:len(crystal)}
    frames,symbols,mismatch=verify()
    known_groups, known_parents, directories, geometries=prior_membership(ROOT/"frozen_v2.csv")
    manifests=[ROOT/"manifest.json",HOME/"tialzr-gpu-dft-20261205-followup-01/manifest.json"]
    beta=next(r for r in json.loads(manifests[0].read_text())["rows"] if r["id"]==CASE.name)
    assert beta["split"]=="train"
    for path in manifests:
        for row in json.loads(path.read_text())["rows"]:
            if row["id"]==CASE.name or row["counts"]!=beta["counts"]:
                continue
            assert row["split"]==beta["split"]
            other=path.parent/"cases"/row["id"]
            atoms=read(other/"POSCAR")
            initial=geometry_sha(atoms.get_chemical_symbols(),atoms.cell,atoms.get_scaled_positions())
            geometries[initial].append(dict(split=row["split"],config_id=row["id"]+"/POSCAR"))
            other_state=other/"state.json"
            if other_state.is_file():
                ref=json.loads(other_state.read_text())
                if ref["state"]=="accepted":
                    _, el, accepted=xml_steps(Path(ref["workdir"])/"vasprun.xml")
                    for f in accepted:
                        k=geometry_sha(el,f["cell"],f["positions"])
                        geometries[k].append(dict(split=row["split"],config_id=row["id"]+"/vasprun.xml"))
                    print("PAIR",row["id"],"last_TOTEN",accepted[-1]["toten"])
    rows=[]
    neighbors=None
    seen=set()
    collisions=[]
    for idx,f in enumerate(frames,1):
        metrics, nearest = geometry(f,symbols,frames[0],neighbors)
        if neighbors is None:
            neighbors=nearest
        fingerprint=geometry_sha(symbols,f["cell"],f["positions"])
        if fingerprint in geometries:
            collisions.append([idx,[(r["split"],r["config_id"]) for r in geometries[fingerprint]]])
        assert fingerprint not in seen
        seen.add(fingerprint)
        rows.append(dict(step=idx, TOTEN_eV=f["toten"], E_sigma0_eV=f["sigma0"],
                         delta_TOTEN_meV_atom=1000*(f["toten"]-frames[0]["toten"])/len(symbols),
                         scf_steps=f["scf_steps"],**metrics,geometry_sha256=fingerprint))
    candidates=[i+1 for i in select_indices(len(rows))]
    for row in rows:
        row["candidate"]=int(row["step"] in candidates)
    with (OUT/"ionic_steps.csv").open("w",newline="") as f:
        csv_output=csv.DictWriter(f,rows[0].keys())
        csv_output.writeheader()
        csv_output.writerows(rows)
    make_plot(rows,candidates)
    print("XML SHA256",sha(ATTEMPT/"vasprun.xml"))
    print("OUTCAR/XML maximum deviations (E eV, F eV/A, stress kbar)",mismatch)
    print("Split group",beta["split_group"],"geometry matches",collisions,"candidates",candidates)
    for key in ("TOTEN_eV","delta_TOTEN_meV_atom","volume_a3_atom","min_distance_A","force_max_eV_A",
                "pressure_GPa","nonaffine_rms_A","bcc_sites","hcp_sites","fcc_sites","original_eight_nn_retained"):
        a=min(rows,key=lambda r:r[key]); b=max(rows,key=lambda r:r[key]); print("RANGE",key,a["step"],a[key],b["step"],b[key])
    for idx in [1,2,5,10,15,21,30,40,50,58,59,60,min(rows,key=lambda r:r["min_distance_A"])["step"]]:
        row=rows[idx-1]
        print("FRAME",json.dumps({k:v for k,v in row.items() if k!="geometry_sha256"},sort_keys=True))
    diff=np.diff([r["delta_TOTEN_meV_atom"] for r in rows])
    print("ENERGY",int((diff>0).sum()),"increases. Largest at",int(np.argmax(diff))+2,float(max(diff)))


if __name__=="__main__":
    main()
