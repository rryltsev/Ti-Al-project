"""Map v4 with periodic multicomponent SOAP and ASAP PCA/UMAP."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import iread
from asaplib.descriptors.atomic_to_global import Atomic_2_Global_Average
from asaplib.reducedim import Dimension_Reducers
from dscribe.descriptors import SOAP
from sklearn.manifold import trustworthiness

SPLITS = ("train", "validation", "test", "external")
SOAP_PARAMETERS = dict(species=["Al", "Ti", "Zr"], r_cut=5.0, n_max=4, l_max=4,
                       sigma=0.50, rbf="gto", periodic=True, average="off",
                       compression={"mode": "off"}, dtype="float64")
UMAP_PARAMETERS = dict(n_components=2, n_neighbors=15, min_dist=0.15, metric="euclidean",
                       n_epochs=500, random_state=42, transform_seed=42, n_jobs=1)
DOMAIN_COLORS = dict(sqs_mod="#4b7fbc", sqs_md="#73b7dc", defect="#c74654", liquid="#d79b23",
                     liquid_redecorated="#936414", bulk_alloy="#298469", strain="#825fb0", ordered="#344557")
SOURCE_COLORS = dict(frozen_v2="#a5adb4", gpu_21050606="#365e9b", reviewed_bcc="#cf7634",
                     gpu_21052311="#008578")
SPLIT_COLORS = dict(train="#77828c", validation="#c89728", test="#3c829e", external="#ad4266")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def vector_for(atoms, soap, reducer):
    assert atoms.pbc.all() and atoms.cell.volume > 0
    assert set(atoms.get_chemical_symbols()) == {"Al","Ti","Zr"}
    local = soap.create(atoms, n_jobs=1)
    _, vector = reducer.create(local, atoms.numbers)
    return vector / np.linalg.norm(vector)


def describe(dataset, soap, reducer):
    members = [json.loads(line) for line in (dataset/"membership.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {r["config_id"]: r for r in members}
    rows, vectors = [], []
    for split in SPLITS:
        for atoms in iread(dataset/(split+".extxyz"), index=":"):
            meta = atoms.info
            row = by_id[meta["config_id"]]
            assert row["split"] == split and row["geometry_sha256"] == meta["geometry_sha256"]
            counts = Counter(atoms.get_chemical_symbols())
            vectors.append(vector_for(atoms,soap,reducer))
            rows.append(dict(config_id=row["config_id"], geometry_sha256=row["geometry_sha256"],
                             split=split, parent_group=row["parent_group"], split_group=row["split_group"],
                             origin=row["origin"], domain=str(meta["domain"]), nTi=counts["Ti"],
                             nAl=counts["Al"], nZr=counts["Zr"], natoms=len(atoms),
                             full_EFS=int(row["use_energy"] and row["use_virial"])))
    assert len(rows) == len(by_id) == len(members) == len({r["geometry_sha256"] for r in rows})
    return rows, np.array(vectors)


def describe_archive(archive, curated, soap, reducer):
    rows, vectors = [], []
    curated_geometries = {r["geometry_sha256"] for r in curated}
    with zipfile.ZipFile(archive) as z:
        keep = {r["config_id"]:r for r in map(json.loads,z.read("frames.jsonl").splitlines())
                if r["curated_decision"]=="archive_only"}
        with io.StringIO(z.read("production.extxyz").decode()) as stream:
            for atoms in iread(stream,format="extxyz",index=":"):
                row=keep.get(atoms.info["config_id"])
                if row is None:
                    continue
                assert row["geometry_sha256"] == atoms.info["geometry_sha256"]
                assert row["geometry_sha256"] not in curated_geometries
                vectors.append(vector_for(atoms,soap,reducer))
                rows.append(dict(row))
    assert len(keep)==len(rows)==len({r["geometry_sha256"] for r in rows})
    return rows,np.array(vectors)


def embeddings(x, train, archive_x):
    # ASAP's scalecenter=False fits centered covariance but projects the input directly.
    # Center explicitly with the training mean, then undo ASAP's default whitening.
    xc = x - x[train].mean(axis=0)
    pca = Dimension_Reducers({"pca":{"type":"PCA","parameter":{"n_components":2,"scalecenter":False}}})
    pca.fit_transform(xc[train])
    loading = pca.engines["pca"].pvec
    eig = 1. / np.sum(loading**2, axis=0)
    pc = pca.transform(xc) * np.sqrt(eig)
    ratio = eig / xc[train].var(axis=0, ddof=1).sum()
    umap = Dimension_Reducers({"umap":{"type":"UMAP", "parameter":UMAP_PARAMETERS}})
    low = np.zeros((len(x),2))
    low[train] = umap.fit_transform(x[train])
    low[~train] = umap.transform(x[~train])
    archive_pc = pca.transform(archive_x-x[train].mean(axis=0)) * np.sqrt(eig)
    archive_low = umap.transform(archive_x)
    return pc, low, ratio, archive_pc, archive_low


def nearest(rows, x, train):
    distances = np.maximum(0., 1. - x @ x.T)
    parents = np.array([r["parent_group"] for r in rows])
    full = np.array([bool(r["full_EFS"]) for r in rows])
    for i, r in enumerate(rows):
        for name, candidates in [("train",train),("full_train",train & full)]:
            allowed = np.flatnonzero(candidates & (parents != parents[i]))
            j = allowed[np.argmin(distances[i,allowed])]
            r[name+"_nn_id"] = rows[j]["config_id"]
            r[name+"_nn_cosine_dist"] = float(distances[i,j])


def plot_panel(axes, rows, xy, field, palette, ratio):
    labels = np.array([r[field] for r in rows])
    if set(labels)-set(palette):
        raise ValueError("Missing colours for "+str(set(labels)-set(palette)))
    for ax, coords, axis_names in zip(axes,xy,
        [(f"PC1 ({ratio[0]:.1%})",f"PC2 ({ratio[1]:.1%})"),("UMAP 1","UMAP 2")]):
        for name, color in palette.items():
            sel = labels == name
            ax.scatter(*coords[sel].T,s=24,alpha=.78,facecolor=color,
                       edgecolor="white",linewidth=.35,label=f"{name} ({sel.sum()})")
        ax.set(xlabel=axis_names[0],ylabel=axis_names[1],aspect="equal")
        ax.margins(.08)
        ax.grid(color="#e1e6e8",linewidth=.6)
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)


def make_plots(out,rows,xy,ratio, archive_rows, archive_xy):
    for file, title, fields in [
        ("soap_domain","Ti–Al–Zr · structural domains",[("domain", DOMAIN_COLORS)]),
        ("soap_source_split","Ti–Al–Zr · provenance and dataset splits",
         [("origin",SOURCE_COLORS),("split",SPLIT_COLORS)]),
        ("soap_full_archive","Ti–Al–Zr · curated frames and additional trajectory steps",
         [("subset",dict(curated="#89949e",accepted="#388c74",ionic_unconverged="#c77726",
                         walltime_interrupted="#8759a1"))])]:
        plotted_rows, plotted_xy = rows, xy
        if file == "soap_full_archive":
            plotted_rows = [{"subset":"curated"} for r in rows]+[{"subset":r["case_state"]} for r in archive_rows]
            plotted_xy = [np.vstack([a,b]) for a,b in zip(xy,archive_xy)]
        fig, axes = plt.subplots(len(fields),2,figsize=(12.6,4.7*len(fields)),squeeze=False)
        fig.subplots_adjust(left=.07,right=.77,bottom=.13 if len(fields)==1 else .08,
                            top=.83 if len(fields)==1 else .9,wspace=.38,hspace=.38)
        fig.suptitle(title, x=.07, ha="left",fontsize=18,weight="semibold")
        for i,(field,palette) in enumerate(fields):
            plot_panel(axes[i],plotted_rows,plotted_xy,field,palette,ratio)
            handles, labels = axes[i,1].get_legend_handles_labels()
            box=axes[i,1].get_position()
            fig.legend(handles,labels,loc="center left",bbox_to_anchor=(.80,box.y0+box.height/2),
                       title=field.replace("_"," ").capitalize(),frameon=False)
        for ax,t in zip(axes[0],["PCA","UMAP"]): ax.set_title(t,fontsize=13)
        fig.savefig(out/(file+".png"),dpi=180,facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    dataset,out = args.dataset,args.out
    out.mkdir(parents=True,exist_ok=True)
    summary = json.loads((dataset/"summary.json").read_text(encoding="utf-8"))
    soap = SOAP(**SOAP_PARAMETERS)
    reducer = Atomic_2_Global_Average({"reducer_type":"average", "element_wise":False})
    rows,x = describe(dataset,soap,reducer)
    archive = dataset/"trajectory_archive"/"gpu_trajectories.zip"
    archive_rows,archive_x = describe_archive(archive,rows,soap,reducer)
    assert np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1.)
    np.savez_compressed(out/"soap_vectors.npz", x=x, config_ids=np.array([r["config_id"] for r in rows]),
                        archive_x=archive_x,archive_ids=np.array([r["config_id"] for r in archive_rows]))
    train = np.array([r["split"]=="train" for r in rows])
    pc,low,ratio,archive_pc,archive_low = embeddings(x, train,archive_x)
    nearest(rows,x,train)
    for r,v,u in zip(rows,pc,low):
        r.update(pc1=v[0],pc2=v[1],umap1=u[0],umap2=u[1])
    with (out/"coordinates.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r,v,u in zip(archive_rows,archive_pc,archive_low):
        r.update(pc1=v[0],pc2=v[1],umap1=u[0],umap2=u[1])
    with (out/"archive_coordinates.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(archive_rows[0]))
        w.writeheader()
        w.writerows(archive_rows)
    make_plots(out,rows,(pc,low),ratio,archive_rows,(archive_pc,archive_low))
    d=np.array([r["train_nn_cosine_dist"] for r in rows])
    baseline=float(np.quantile(d[train],.95))
    stats={}
    for split in SPLITS:
        sel=np.array([r["split"]==split for r in rows])
        stats[split]=dict(n=int(sel.sum()),median=float(np.median(d[sel])),
            p95=float(np.quantile(d[sel],.95)),max=float(d[sel].max()),
            above_train_p95=int((d[sel]>baseline).sum()),
            above_train_p95_parent_groups=sorted({rows[i]["parent_group"] for i in np.flatnonzero(sel & (d>baseline))}))
    info=dict(dataset=summary.get("version",dataset.name),shape=list(x.shape),
              archive_geometry_count=len(archive_rows),archive_sha256=sha(archive),
              inputs={f:sha(dataset/f) for f in [s+".extxyz" for s in SPLITS]+["membership.jsonl","summary.json"]},
              versions={s:version(s) for s in ["asaplib","ase","dscribe","numpy","scipy","scikit-learn","umap-learn","numba","pynndescent","matplotlib"]},
              soap=SOAP_PARAMETERS,aggregation="asaplib Atomic_2_Global_Average across all atoms; frame L2 normalization",
              fit="train geometry only; validation, test, external projected out of sample",
              pca="ASAP PCA, center on train, remove native whitening, axes in normalized SOAP units",
              train_explained_variance_ratio=ratio.tolist(),umap=UMAP_PARAMETERS,
              trustworthiness_k10_all=dict(pca=trustworthiness(x,pc,n_neighbors=10),umap=trustworthiness(x,low,n_neighbors=10)),
              nn_reference="cosine distance to closest train frame from a distinct parent group; same exclusion for full-train neighbour",
              nn_train_reference_stats=stats)
    (out/"map_metadata.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()

