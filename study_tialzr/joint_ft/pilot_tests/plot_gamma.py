"""Plot the experimental and relaxed gamma-phase lattice metrics from the scored results."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "crystals/gamma.json").read_text(encoding="utf-8"))
    spec = json.loads((ROOT.parents[1] / "gamma_lattice/spec.json").read_bytes())
    experiments = spec["experiments"]
    x = [r["composition_exp_at_pct"]["Zr"] for r in experiments]
    keys = ("a_A", "c_A", "c_over_a")
    axes_labels = ("a, Å", "c, Å", "c/a")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1))
    for ax, key, label in zip(axes, keys, axes_labels):
        observed = [r[key] if key != "c_over_a" else r["c_A"]/r["a_A"] for r in experiments]
        ax.plot(x, observed, "ko-", label="Эксперимент", lw=1.2, ms=5, zorder=5)
        for model in data["models"]:
            family, state = model["model"].rsplit("_", 1)
            accepted = [r for r in model["compositions"] if r["all_decorations_accepted"]]
            xs = [r["composition_model_at_pct"]["Zr"] for r in accepted]
            rows = [r["properties"][key] for r in accepted]
            color = {"DPA4-Air": "#21649c", "DPA4C-Air": "#ab4717"}[family]
            line = {"pretrained": "--", "finetuned": "-", "lora16": ":"}[state]
            state_name = {"pretrained": "исх.", "finetuned": "FT", "lora16": "LoRA-16"}[state]
            marker = {"pretrained": None, "finetuned": "s", "lora16": "^"}[state]
            if state == "lora16":
                color = "#287a4c"
            ax.plot(xs, [r["mean"] for r in rows], ls=line, color=color, lw=1.8,
                    marker=marker, ms=3, label=family+" "+state_name)
            ax.vlines(xs, [r["decoration_min"] for r in rows], [r["decoration_max"] for r in rows],
                      color=color, alpha=.55, lw=1)
        ax.set_xlabel("Zr в γ-фазе, ат.%")
        ax.set_ylabel(label)
        ax.set_xticks([5, 10, 14])
        ax.grid(axis="y", alpha=.22)
        ax.spines[["right", "top"]].set_visible(False)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    handles, labels = axes[0].get_legend_handles_labels()
    two_rows = len(handles) > 5
    fig.legend(handles, labels, loc="lower center", ncol=3 if two_rows else len(handles), frameon=False)
    fig.tight_layout(rect=(0, .18 if two_rows else .1, 1, 1))
    fig.savefig(ROOT / "crystals/gamma_lattice.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
