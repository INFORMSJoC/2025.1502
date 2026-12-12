"""Penalty interpolation figure: approximation ratio and feasibility vs t.

Reads the aggregated noisy-simulation results (results/*.npz) and draws the
two-panel figure used in the paper. Each model has its own color, line style
and marker so the figure reads in black and white as well as in color.

Usage:
    python scripts/plot_penalty_interpolation.py \
        results/Noisy_Results_P1_random_init_10_graphs_cvar_violations.npz \
        results/figures/penalty_interpolation
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# (label, npz key prefix, color, linestyle, marker)
CURVES = [
    ("QUBO", "QUBO", "#0077BB", "-", "o"),
    ("R-QUBO", "RQUBO", "#EE7733", "--", "s"),
    ("Dicke QUBO", "DICKE_QUBO", "#228833", "-.", "^"),
    ("Dicke R-QUBO", "DICKE_RQUBO", "#009988", (0, (5, 1, 1, 1, 1, 1)), "D"),
    ("Penalty+Mixer QUBO", "PENALTY_MIXER_QUBO", "#EE3377", (0, (1, 1)), "v"),
]
# Penalty-free baselines, drawn as horizontal reference lines.
BASELINES = [
    ("XY Mixer", "XY_MIXER", "#CC3311", (0, (3, 1, 1, 1)), "P"),
    ("XY Mixer (no agg)", "XY_MIXER_NO_AGG", "#56B4E9", (0, (8, 3)), "X"),
]
FILL_ALPHA = 0.10


def main(npz_path, out_stem):
    data = np.load(npz_path, allow_pickle=True)
    n_pens = data["QUBO_EXP_VALS"].shape[1]
    t = np.linspace(0, 1, n_pens)

    plt.rcParams["lines.linewidth"] = 2.0
    fig, axs = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
    panels = [("EXP_VALS", "Approximation Ratio"),
              ("FEASIBILITY", "Feasibility Probability")]

    for ax, (suffix, ylabel) in zip(axs, panels):
        for label, key, color, ls, marker in CURVES:
            k = f"{key}_{suffix}"
            if k not in data:
                continue
            vals = data[k]
            mean, std = vals.mean(axis=0), vals.std(axis=0)
            ax.plot(t, mean, label=label, color=color, linestyle=ls,
                    marker=marker, markersize=8, markerfacecolor="white",
                    markeredgewidth=1.6, clip_on=False, zorder=3)
            ax.fill_between(t, mean - std, mean + std, color=color,
                            alpha=FILL_ALPHA, linewidth=0)
        for label, key, color, ls, marker in BASELINES:
            k = f"{key}_{suffix}"
            if k not in data:
                continue
            vals = np.asarray(data[k])
            mean, std = vals.mean(), vals.std()
            # Horizontal line with markers at the t grid so it is identifiable in print.
            ax.plot(t, np.full_like(t, mean), label=label, color=color,
                    linestyle=ls, marker=marker, markersize=8,
                    markerfacecolor=color, markeredgecolor="black",
                    markeredgewidth=0.8, clip_on=False, zorder=2)
            ax.axhspan(mean - std, mean + std, color=color, alpha=0.08,
                       linewidth=0)
        ax.grid(True, which="both", linestyle=":", alpha=0.5)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.tick_params(labelsize=14)
        ax.set_xlim(0, 1)

    axs[1].set_xlabel("t", fontsize=14)
    axs[1].set_xticks([0, 0.5, 1])
    axs[1].set_xticklabels(["0 (tight)", "0.5", "1 (naive)"], fontsize=12)

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97),
               ncol=3, fontsize=11, frameon=True, handlelength=3.5)
    fig.tight_layout(rect=[0, 0, 1, 0.85])

    out = Path(out_stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    fig.savefig(f"{out}.png", dpi=200, bbox_inches="tight")
    # Grayscale preview to check black-and-white readability.
    from PIL import Image
    Image.open(f"{out}.png").convert("L").save(
        out.parent / (out.name + "_grayscale_preview.png"))
    print("wrote", f"{out}.pdf")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
