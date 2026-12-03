"""Plot full-panel validation and native training logs for the three long schedules."""
import csv
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent / "learning_curves"
sys.path.insert(0, str(SHORT))
from plot import read_segment


def read_validation(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = []
    for step in range(0, 5001, 500):
        cohort = [r for r in rows if int(r["model"].removeprefix("step")) == step]
        overall, = [r for r in cohort if r["dimension"] == "all"]
        december, = [r for r in cohort if r["dimension"] == "source" and r["subset"] == "december"]
        if (overall["frames"], overall["groups"], december["frames"]) != ("51", "11", "19"):
            raise ValueError(f"Invalid validation membership at {step} in {path}")
        result.append(dict(step=step, F_group=float(overall["F_group_RMSE_eV_A"]),
                           F_all=float(overall["F_RMSE_eV_A"]), F_Zr=float(overall["F_Zr_RMSE_eV_A"]),
                           E_dec=float(december["E_MAE_meV_atom"]), S_dec=float(december["S_RMSE_GPa"])))
    for row in result:
        row["F_change_pct"] = 100*(row["F_group"]/result[0]["F_group"]-1)
    return result


def test_metrics(path, state):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == state]
    full, = [r for r in rows if r["dimension"] == "all"]
    dec, = [r for r in rows if r["dimension"] == "source" and r["subset"] == "december"]
    assert (full["frames"], full["groups"], dec["frames"]) == ("87", "24", "7")
    return dict(test_group_F_eV_A=float(full["F_group_RMSE_eV_A"]), test_F_eV_A=float(full["F_RMSE_eV_A"]),
                test_Zr_F_eV_A=float(full["F_Zr_RMSE_eV_A"]), test_dec_E_meV_atom=float(dec["E_MAE_meV_atom"]),
                test_dec_stress_GPa=float(dec["S_RMSE_GPa"]))


def export_comparison(table):
    with (SHORT / "fixed_validation.csv").open(encoding="utf-8-sig", newline="") as f:
        short_scores = {(r["model"], int(r["step"])): float(r["F_group_RMSE_eV_A"])
                        for r in csv.DictReader(f)}
    archive = HERE.parent / "results/test/metrics.csv"
    lora_short = HERE.parent / "lora16_air/scores/test/metrics.csv"
    branches = [
        ("DPA4-Air · полное", archive, "DPA4-Air-finetuned", HERE / "air/scores/test/metrics.csv", "{}"),
        ("DPA4C-Air · полное", archive, "DPA4C-Air-finetuned", HERE / "cair/metrics/test/metrics.csv", "selected_step{}"),
        ("DPA4-Air · LoRA r=16", lora_short, "lora16", HERE / "lora16/test/scores/metrics.csv", "step{:04d}"),
    ]
    rows = []
    for name, short_test, short_label, long_test, long_label in branches:
        base_name = "DPA4C-Air-pretrained" if name.startswith("DPA4C") else "DPA4-Air-pretrained"
        winner, = [r for r in table if r["model"] == name and r["selected"]]
        step = winner["step"]
        for horizon, chosen, val, path, state in [
            (0, 0, short_scores[name, 0], archive, base_name),
            (1000, 1000, short_scores[name, 1000], short_test, short_label),
            (5000, step, winner["F_group"], long_test, long_label.format(step)),
        ]:
            rows.append(dict(model=name, horizon=horizon, selected_step=chosen, validation_group_F_eV_A=val,
                             **test_metrics(path, state)))
    with (HERE / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def finish_figure(fig, panel, filename, top):
    for ax in panel:
        ax.set_xticks(range(0, 5001, 1000))
        ax.set_xlim(-150, 5150)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=.65, color="#dbe2e7")
    handles, labels = panel[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, top), h_pad=1.8, w_pad=2)
    fig.savefig(HERE / filename, dpi=175, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def main(only_logs):
    lora_val = HERE / "lora16/validation"
    models = [
        ("DPA4-Air · полное", "#195890", "o", "air", HERE / "air/scores/validation/metrics.csv"),
        ("DPA4C-Air · полное", "#b45717", "s", "cair", HERE / "cair/assessment/collected/metrics/metrics.csv"),
        ("DPA4-Air · LoRA r=16", "#147354", "D", "lora16", lora_val / "scores/metrics.csv"),
    ]
    raw, native = plt.subplots(1, 2, figsize=(10.2, 3.7), sharex=True, sharey=True)
    for label, color, marker, key, _ in models:
        folder = HERE / key / ("training" if key == "air" else "collected")
        log = read_segment(folder / "lcurve.out", 0, 5000)
        if [r["step"] for r in log] != [1, *range(100, 5001, 100)]:
            raise ValueError(f"Incomplete native training log: {key}")
        for ax, metric in zip(native, ("mae_f_trn", "mae_f_val")):
            ax.plot([r["step"] for r in log], [r[metric] for r in log], marker=marker, markersize=2.7,
                    color=color, ls="--" if key == "lora16" else "-", lw=1.6, label=label)
    native[0].set_title("Обучение", fontsize=11)
    native[1].set_title("Выборочные валидационные батчи", fontsize=11)
    native[0].set_ylabel("Средняя норма ошибки силы, эВ/Å")
    for ax in native:
        ax.set_xlabel("Шаг оптимизатора")
    finish_figure(raw, native, "learning_curves.png", .89)
    if only_logs:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.7), sharex=True)
    quantities = [
        ("F_group", "Силы · 51 структура", "Групповая RMSE, эВ/Å"),
        ("F_change_pct", "Силы · изменение к исходной модели", "Изменение RMSE, %"),
        ("E_dec", "Энергия · 19 декабрьских структур", "MAE, мэВ/атом"),
        ("S_dec", "Напряжения · те же 19 структур", "RMSE, ГПа"),
    ]
    table = []
    for label, color, marker, key, path in models:
        rows = read_validation(path)
        steps = [row["step"] for row in rows]
        style = dict(color=color, ls="--" if key == "lora16" else "-", lw=1.6, label=label)
        winner = min(rows, key=lambda row: row["F_group"])
        table.extend(dict(model=label, **r, selected=r["step"] == winner["step"]) for r in rows)
        for ax, (measure, title, ylabel) in zip(axes.ravel(), quantities):
            ax.plot(steps, [r[measure] for r in rows], marker=marker, markersize=4.2, **style)
            ax.plot(winner["step"], winner[measure], marker="o", markersize=10, mec=color, mfc="none", lw=0)
            ax.set_title(title, fontsize=11)
            ax.set_ylabel(ylabel)
    for ax in axes[-1]:
        ax.set_xlabel("Шаг оптимизатора")
    finish_figure(fig, axes.ravel(), "fixed_validation.png", .94)
    with (HERE / "fixed_validation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    export_comparison(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logs-only", action="store_true")
    main(p.parse_args().logs_only)
