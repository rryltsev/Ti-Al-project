"""Compare saved checkpoints on the complete, unchanged Ti–Al–Zr validation set."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parent
JOINT = OUT.parent
sys.path.insert(0, str(JOINT))
from score_holdout import measure, references, summarize


def read_score(prediction, refs):
    raw = prediction.read_bytes()
    predictions = [json.loads(line) for line in raw.splitlines()]
    ids = [row["config_id"] for row in predictions]
    if len(ids) != len(refs) or set(ids) != set(refs):
        raise ValueError(f"Validation membership mismatch: {prediction}")
    frames = [measure(refs[row["config_id"]], row) for row in predictions]
    result = summarize(frames)
    return result, hashlib.sha256(raw).hexdigest()


def main():
    reference = JOINT / "data/validation.extxyz"
    reference_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
    manifest = json.loads((JOINT / "data/summary.json").read_bytes())
    if reference_hash != manifest["file_sha256"][reference.name]:
        raise ValueError("Validation file differs from the frozen split.")
    refs = references(reference)
    air = JOINT / "dpa4_air/collected/results"
    cair = JOINT / "dpa4c_air/collected/results"
    lora = JOINT / "lora16_air/collected/results"
    runs = [
        ("DPA4-Air · полное", "air", "#195890", "o", air, air),
        ("DPA4C-Air · полное", "cair", "#b45717", "s", cair, cair),
        ("DPA4-Air · LoRA r=16", "lora16", "#147354", "D", air, lora),
    ]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for name, key, color, marker, initial, final in runs:
        scores = []
        mid = OUT / "validation500" / key
        if key == "cair":
            mid = mid / "collected"
        for step, file in ((0, initial / "pretrained-validation.jsonl"),
                           (500, mid / "validation.jsonl"),
                           (1000, final / "finetuned-validation.jsonl")):
            result, digest = read_score(file, refs)
            if (result["frames"], result["groups"]) != (51, 11):
                raise ValueError(f"Unexpected panel for {name}, step {step}")
            score = result["F_group_RMSE_eV_A"]
            scores.append(score)
            rows.append(dict(model=name, step=step, frames=result["frames"], groups=result["groups"],
                             F_group_RMSE_eV_A=score, change_vs_step0_pct=100*(score/scores[0]-1),
                             reference_sha256=reference_hash, prediction=file.relative_to(JOINT).as_posix(),
                             prediction_sha256=digest))
        style = dict(marker=marker, ls="--" if key == "lora16" else "-", color=color,
                     lw=1.8, ms=6, label=name)
        axes[0].plot([0, 500, 1000], scores, **style)
        axes[1].plot([0, 500, 1000], [100*(v/scores[0]-1) for v in scores], **style)
    with (OUT / "fixed_validation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    axes[0].set_ylabel("RMSE компонент сил, эВ/Å")
    axes[0].set_title("Равный вес 11 физических групп", fontsize=11)
    axes[1].set_ylabel("Изменение RMSE, %")
    axes[1].set_title("Относительно исходной модели", fontsize=11)
    axes[1].axhline(0, lw=.8, color="#84929c", zorder=0)
    for ax in axes:
        ax.set_xlabel("Шаг оптимизатора")
        ax.set_xticks([0, 500, 1000])
        ax.set_xlim(-60, 1060)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=.6, color="#dbe2e7")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .89), w_pad=2.2)
    fig.savefig(OUT / "fixed_validation.png", dpi=175, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


if __name__ == "__main__":
    main()
