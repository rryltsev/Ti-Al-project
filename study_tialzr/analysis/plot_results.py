"""Plot signed formation energies and the composition trend against the archived references."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parents[1]
out=root/"analysis/figures"
out.mkdir(parents=True,exist_ok=True)
spec=json.loads((root/"references/benchmark.json").read_text(encoding="utf-8"))
colors={"grace":"#206986","dpa4":"#c0582d"}
names={"grace":"GRACE-2L","dpa4":"DPA4-neo"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelcolor":"#24343b","text.color":"#24343b",
                     "savefig.facecolor":"white"})


def formation():
    phases=[r for r in spec["phases"] if r["role"]=="ternary"]
    pos={p["id"]:i for i,p in enumerate(phases)}
    fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
    handles=[]
    for family,color in colors.items():
        path=root/"analysis"/family/"properties_by_phase.csv"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig") as f:
            rows={(r["id"],r["model"]):r for r in csv.DictReader(f)}
        height={"grace":-0.12,"dpa4":0.12}[family]
        for mid,y in pos.items():
            x=[]
            for stage,marker in (("pretrained","o"),("finetuned","D")):
                r=rows.get((mid,stage),{})
                if not r.get("Hf_error_meV_atom"):
                    continue
                x.append(float(r["Hf_error_meV_atom"]))
                ax.scatter(x[-1],y+height,marker=marker,s=45 if stage=="pretrained" else 24,
                           facecolor="white" if stage=="pretrained" else color,edgecolor=color,linewidth=1.1,zorder=4)
            if len(x)==2:
                ax.plot(x,[y+height]*2,color=color,lw=1.3)
        handles.append(Line2D([0],[0],color=color,lw=2,label=names[family]))
    ax.axvline(0,color="#71858b",ls="--",lw=1)
    labels=[]
    for p in phases:
        formula=p["formula"]
        if p["id"].startswith("APS"):
            formula=("Zr на Ti" if p["id"].endswith("Ti") else "Zr на Al")
        source="MP" if p["source"].startswith("Materials") else ("JARVIS" if p["source"].startswith("JARVIS") else "CASTEP")
        labels.append(formula+"   ·   "+source)
    ax.set_yticks(list(pos.values()),labels)
    ax.invert_yaxis()
    for row in range(len(phases)-1):
        if phases[row]["source"]!=phases[row+1]["source"]:
            ax.axhline(row+0.5,color="#cdd6d9",lw=.8)
    ax.grid(axis="x",color="#e5ebed")
    ax.set_axisbelow(True)
    ax.set_xlabel("Отклонение от DFT, мэВ/атом")
    ax.set_title("Энергия образования тройных фаз",loc="left",fontweight="bold")
    handles.extend([Line2D([0],[0],marker="o",mfc="white",mec="#43565e",ls="",label="Исходная"),
                    Line2D([0],[0],marker="D",color="#43565e",ms=5,ls="",label="Дообученная")])
    fig.legend(handles=handles,ncol=len(handles),frameon=False,loc="outside lower center")
    fig.savefig(out/"formation_errors.png",dpi=165)
    plt.close(fig)


def gamma():
    path=root/"gamma_lattice/results/comparison.json"
    if not path.exists():
        path=root/"gamma_lattice/results/GRACE.json"
    if not path.exists():
        return
    data=json.loads(path.read_text(encoding="utf-8"))
    # Read the measured coordinates from the primary table, indexed by experiment name.
    with (root/"references/experimental_lattice.csv").open(encoding="utf-8-sig") as fp:
        exp={r["alloy"]:r for r in csv.DictReader(fp)}
    fig,axes=plt.subplots(1,3,figsize=(11,3.9),layout="constrained")
    ids=["Z5","Z6","Z4"]
    for ax,prop,lab in zip(axes,("a_A","c_A","c_over_a"),("a, Å","c, Å","c/a")):
        xx=[float(exp[i]["Zr_at_pct"]) for i in ids]
        yy=[float(exp[i][prop]) if prop!="c_over_a" else float(exp[i]["c_A"])/float(exp[i]["a_A"]) for i in ids]
        ax.plot(xx,yy,marker="s",color="#20272a",lw=1.2,label="Эксперимент",markersize=5)
        for model in data["models"]:
            name=model["model"].lower()
            family="grace" if "grace" in name else "dpa4"
            fit="finetuned" in name
            xp=[];yp=[];lower=[];upper=[]
            for c in model["compositions"]:
                if not c["all_decorations_accepted"]:
                    continue
                p=c["properties"][prop]
                xp.append(c["composition_model_at_pct"]["Zr"]);yp.append(p["mean"])
                lower.append(p["mean"]-p["decoration_min"]);upper.append(p["decoration_max"]-p["mean"])
            if xp:
                ii=np.argsort(xp);x=np.asarray(xp)[ii];y=np.asarray(yp)[ii]
                ax.errorbar(x,y,yerr=np.array([lower,upper])[:,ii],marker="D" if fit else "o",
                            mfc=colors[family] if fit else "white",markersize=4,
                            color=colors[family],ls="--" if fit else "-",lw=1.1,
                            label=names[family]+(" FT" if fit else " pre"),capsize=2)
        ax.set_title(lab,loc="left",fontweight="bold")
        ax.set_xlabel("Zr, ат.%");ax.grid(color="#e7ecee",lw=.7);ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=len(labels),frameon=False)
    fig.savefig(out/"gamma_lattice.png",dpi=165)
    plt.close(fig)


formation()
gamma()
