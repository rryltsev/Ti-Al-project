"""Draw the fixed-budget retrieval and force-error comparisons from the two CSV tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np


HERE = Path(__file__).resolve().parent
COHORTS = {
    "all_DFT": "Основная панель",
    "TiAlZr_legacy36": "Ti–Al–Zr, пять доменов",
    "Si24_DFT": "Панель с Si",
    "Ti-Al-Zr-Si": "Четверные дефекты",
    "quaternary16": "Четверные с DFT",
}
METHODS = ("U0", "U1", "U2", "Air+C", "Air+G", "C+G")
TARGETS = {"compact": "DPA4C-Air", "mean": "Среднее трёх моделей"}
HEAT = LinearSegmentedColormap.from_list("hits", ["#eff3f5", "#91c7d3", "#16607b", "#0b3f57"])
INK = "#1d3340"
DEFECT = "#356caa"
LIQUID = "#c05c13"


def read_csv(filename):
    with (HERE / filename).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def draw_hits(ax, results, target):
    matrix = []
    row_labels = []
    for cohort, name in COHORTS.items():
        rows = [results[cohort, method, target] for method in METHODS]
        budgets = {(int(row["k"]), int(row["N"])) for row in rows}
        if len(budgets) != 1:
            raise ValueError(f"Different budgets for {cohort} ({target})")
        budget, size = budgets.pop()
        hits = [int(row["hits"]) for row in rows]
        matrix.append(np.asarray(hits) / budget)
        row_labels.append(f"{name}   {budget}/{size}")
        for j, n in enumerate(hits):
            color = "white" if n / budget >= 0.57 else INK
            ax.text(j, len(matrix) - 1, str(n), ha="center", va="center",
                    fontsize=12, color=color, weight="bold" if METHODS[j] == "U1" else "normal")
    ax.imshow(matrix, cmap=HEAT, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(row_labels)), labels=row_labels)
    ax.set_xticks(range(len(METHODS)), labels=("U₀", "U₁", "U₂", "Air+C", "Air+G", "C+G"))
    ax.get_xticklabels()[1].set_fontweight("bold")
    ax.set_xticks(np.arange(len(METHODS) - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(len(row_labels) - 1) + 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(axis="both", which="both", length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_scatter(ax, rows, target, limit):
    field = target + "_error"
    ax.plot([0, limit], [0, limit], "--", lw=1.2, color="#707e86", zorder=1)
    for row in rows:
        liquid = row["domain"] == "liquid"
        color, marker = (LIQUID, "D") if liquid else (DEFECT, "o")
        x, y = float(row["U1"]), float(row[field])
        ax.scatter(x, y, s=49, c=color, marker=marker, edgecolors="white", lw=0.6, zorder=2)
        if "compressed_6161" in row["config_id"]:
            offset = (-10, 14) if x > limit * 0.62 else (14, 16)
            ax.annotate("6161", xy=(x, y), xytext=offset, textcoords="offset points",
                        ha="right" if offset[0] < 0 else "left", fontsize=9, color=LIQUID,
                        arrowprops={"arrowstyle": "-", "color": LIQUID, "lw": 0.8}, zorder=3)
    ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal", xlabel="Неопределённость U₁, эВ/Å",
           ylabel="Максимальная ошибка силы, эВ/Å")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e1e8eb", lw=0.7)
    ax.set_axisbelow(True)


def main():
    frames = [r for r in read_csv("frames.csv") if r["composition"] == "Ti-Al-Zr-Si"
              and r["mean_error"] and r["compact_error"]]
    if len(frames) != 16 or sum(r["domain"] == "liquid" for r in frames) != 4:
        raise ValueError("Expected 12 labelled quaternary defects and 4 labelled quaternary liquids")
    selection = {(r["cohort"], r["method"], r["target"]): r for r in read_csv("selection.csv")}
    largest = max(float(row[key]) for row in frames for key in ("U1", "compact_error", "mean_error"))
    limit = np.ceil(1.07 * largest * 10) / 10
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#91a0a6",
                         "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK})
    fig = plt.figure(figsize=(12.8, 8.35))
    top = fig.add_gridspec(1, 2, left=.18, right=.973, top=.83, bottom=.64, wspace=.72)
    bottom = fig.add_gridspec(1, 2, left=.085, right=.925, top=.465, bottom=.105, wspace=.22)
    fig.text(.035, .96, "Отбор конфигураций по разбросу сил", fontsize=22, weight="bold")
    fig.text(.035, .899, "Сколько из k худших по DFT ячеек попало в первые k по расхождению моделей",
             fontsize=13, weight="bold")
    for col, (target, label) in enumerate(TARGETS.items()):
        ax = fig.add_subplot(top[0, col])
        draw_hits(ax, selection, target)
        ax.set_title(label, fontsize=12, weight="bold", pad=8)
        ax = fig.add_subplot(bottom[0, col])
        draw_scatter(ax, frames, target, limit)
        ax.set_title(label, fontsize=12, weight="bold", pad=8)
    fig.text(.035, .563, "Указан бюджет k/N. Цвет показывает долю найденных из k. "
             "Air — DPA4-Air, C — DPA4C-Air, G — GRACE.", fontsize=10)
    fig.text(.035, .52, "Ошибка силы на 16 размеченных конфигурациях Ti–Al–Zr–Si",
             fontsize=13, weight="bold")
    legend = [Line2D([], [], color="none", marker="o", markerfacecolor=DEFECT,
                     markeredgecolor="none", label="Дефект"),
              Line2D([], [], color="none", marker="D", markerfacecolor=LIQUID,
                     markeredgecolor="none", label="Жидкость"),
              Line2D([], [], color="#707e86", lw=1.2, ls="--", label="Ошибка равна U₁")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .008),
               frameon=False, ncol=3, handletextpad=.6, columnspacing=2)
    fig.savefig(HERE / "selection_and_errors.png", dpi=170, bbox_inches="tight", pad_inches=.16,
                facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
