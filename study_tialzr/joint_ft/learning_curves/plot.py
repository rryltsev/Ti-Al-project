"""Plot the accepted optimization trajectory; omit discarded steps after restarts."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parent
JOINT = OUT.parent
MODELS = (
    ("DPA4-Air · полное", "#195890", "o", [(JOINT / "dpa4_air/collected/lcurve.out", 0, 1000)]),
    ("DPA4C-Air · полное", "#b45717", "s", [(JOINT / "dpa4c_air/collected/lcurve.out", 0, 1000)]),
    ("DPA4-Air · LoRA r=16", "#147354", "D", [
        (OUT / "lora16-cpu_first-21040231.out", 0, 500),
        (OUT / "lora16-cpu_resume-21040239.out", 500, 600),
        (OUT / "lora16-gpu_resume-21040268.out", 600, 1000)]),
)
FIELDS = "step mae_e_val mae_e_trn mae_f_val mae_f_trn mae_v_val mae_v_trn rmse_val rmse_trn lr".split()


def read_segment(path, after, until):
    lines = path.read_bytes().decode().splitlines()
    if not lines:
        return []
    if lines[0].lstrip("# ").split() != FIELDS:
        raise ValueError(f"Unrecognized header in {path}")
    records = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        values = line.split()
        if len(values) != len(FIELDS):
            raise ValueError(f"Invalid data in {path}: {line}")
        step = int(values[0])
        if after < step <= until:
            row = dict(zip(FIELDS, map(float, values), strict=True))
            row["step"] = step
            records.append(row)
    return records


def main():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.labelcolor":"#253342","axes.edgecolor":"#9ca7af",
                         "xtick.color":"#34424f","ytick.color":"#34424f"})
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), sharex=True, sharey="row")
    table, provenance = [], {}
    last = {}
    for label, color, marker, files in MODELS:
        obs = []
        for path, lower, upper in files:
            obs.extend(read_segment(path, lower, upper))
            provenance[str(path.relative_to(JOINT).as_posix())] = hashlib.sha256(path.read_bytes()).hexdigest()
        steps = [r["step"] for r in obs]
        if not steps or sorted(set(steps)) != steps:
            raise ValueError(f"Empty or nonmonotone series for {label}")
        last[label] = steps[-1]
        table.extend(dict(model=label, **r) for r in obs)
        for i, metric in enumerate(("mae_f", "rmse")):
            for j, panel in enumerate(("trn", "val")):
                axes[i,j].plot(steps, [r[metric+"_"+panel] for r in obs], color=color,
                               marker=marker, ms=4.3, lw=1.8, alpha=.95, label=label,
                               ls="--" if "LoRA" in label else "-")
    with (OUT / "curves.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["model", *FIELDS])
        writer.writeheader()
        writer.writerows(table)
    (OUT / "provenance.json").write_text(json.dumps({"last_plotted_step":last,"sha256":provenance},
                                                    indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    axes[0,0].set_title("Обучение", fontweight="bold")
    axes[0,1].set_title("Валидационные батчи", fontweight="bold")
    axes[0,0].set_ylabel("Средняя норма ошибки силы, эВ/Å")
    axes[1,0].set_ylabel("Корень из составной потери DeePMD")
    for ax in axes[1,:]:
        ax.set_xlabel("Шаг оптимизатора")
    for ax in axes.ravel():
        ax.set_xlim(-20,1020)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",lw=.6,color="#dbe2e7")
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.991),ncol=3,frameon=False)
    fig.tight_layout(rect=(.01,.025,.995,.925),h_pad=2.0,w_pad=2)
    fig.savefig(OUT / "learning_curves.png",dpi=175,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)


if __name__=="__main__":
    main()
