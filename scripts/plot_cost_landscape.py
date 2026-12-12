"""CVaR cost-landscape figure (alpha = 0.25) over the QAOA angles (gamma, beta).

Reads results/cost_landscape_cvar_a0.25.npz (one 1000 x 1000 grid per model)
and draws the five-panel figure. Uses the sequential 'viridis' colormap, whose
lightness rises monotonically, so the figure reads in black and white.
The filled contours are rasterized to keep the PDF small.

Usage:
    python scripts/plot_cost_landscape.py \
        results/cost_landscape_cvar_a0.25.npz results/figures/cost_landscape_cvar_a0.25
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

CMAP = "viridis"
CONTOUR_LEVELS = 150
PANELS = [
    ("QUBO tight", "(a) Tight penalty"),
    ("QUBO naive", "(b) Naive penalty"),
    ("QUBO (XY)", "(c) XY mixer"),
    ("RQUBO tight", "(d) Tight penalty"),
    ("RQUBO naive", "(e) Naive penalty"),
]

plt.rcParams.update({
    "font.size": 11, "axes.labelsize": 14, "axes.titlesize": 14,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "mathtext.fontset": "cm",
})


def key(label):
    return label.replace(" ", "_").replace("(", "").replace(")", "")


def main(npz_path, out_stem):
    d = np.load(npz_path)
    gamma, beta = d["gamma_vals"], d["beta_vals"]
    G, B = np.meshgrid(gamma, beta)

    fig = plt.figure(figsize=(17, 8.8))
    gs = fig.add_gridspec(2, 6, wspace=0.55, hspace=0.38, left=0.065,
                          right=0.98, top=0.90, bottom=0.09)
    # Three panels on top, two centered below.
    slots = [(0, 0), (0, 2), (0, 4), (1, 1), (1, 3)]
    axes = [fig.add_subplot(gs[r, c:c + 2]) for r, c in slots]

    for j, (ax, (label, title)) in enumerate(zip(axes, PANELS)):
        land = d[f"landscape_{key(label)}"].astype(float)
        cf = ax.contourf(G, B, land, levels=CONTOUR_LEVELS, cmap=CMAP)
        cf.set_rasterized(True)
        cax = make_axes_locatable(ax).append_axes("right", size="3.2%", pad=0.12)
        cbar = fig.colorbar(cf, cax=cax)
        cbar.ax.tick_params(labelsize=9)
        if j in (2, 4):
            cbar.set_label(r"CVaR$_\alpha$ objective", fontsize=10)

        gopt, bopt, _ = d[f"optimum_{key(label)}"]
        # Black star with white edge: visible on both the dark and bright ends.
        ax.plot(gopt, bopt, marker="*", color="black", markersize=12,
                markeredgecolor="white", markeredgewidth=1.0, clip_on=False,
                zorder=5)
        ax.set_xlabel(r"$\gamma$")
        ax.set_title(title)
        ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi])
        ax.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
        ax.set_yticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
        ax.set_yticklabels([r"$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
        ax.margins(x=0.03, y=0.03)

    axes[0].set_ylabel(r"$\beta$")
    axes[3].set_ylabel(r"$\beta$")
    for ax in (axes[1], axes[2], axes[4]):
        ax.tick_params(axis="y", labelleft=False)

    out = Path(out_stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{out}.png", bbox_inches="tight", dpi=150)
    from PIL import Image
    Image.open(f"{out}.png").convert("L").save(
        out.parent / (out.name + "_grayscale_preview.png"))
    print("wrote", f"{out}.pdf")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
