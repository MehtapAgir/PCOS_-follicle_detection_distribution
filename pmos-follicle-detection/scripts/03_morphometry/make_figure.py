import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
out = sys.argv[1]
s = pd.read_csv(f"{out}/per_image_summary.csv"); f = pd.read_csv(f"{out}/follicles_per_box.csv")
C = {"PCOS": "#257de0", "control": "#f47230"}   # categorical slots 1,2 (fixed order)
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": SUB,
                     "xtick.color": SUB, "ytick.color": SUB})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), facecolor="white")
rng = np.random.default_rng(1)
panels = [(axes[0], s, "num_follicles", "Follicles per image", "Number of follicles"),
          (axes[1], f, "diameter_px", "Follicle diameter, per follicle", "Equivalent diameter (px)")]
for ax, df, col, title, ylab in panels:
    for i, g in enumerate(["PCOS", "control"]):
        v = df.loc[df.group == g, col].dropna().to_numpy()
        ax.scatter(i + rng.uniform(-.22, .22, len(v)), v, s=9, color=C[g], alpha=.35, linewidths=0, zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([i, i], [q1, q3], color=INK, lw=2, solid_capstyle="round", zorder=3)
        ax.scatter([i], [med], s=46, color="white", edgecolor=INK, linewidths=1.6, zorder=4)
        ax.text(i + .3, med, f"median {med:.0f}", va="center", fontsize=9, color=INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"PCOS\n(n={int((df.group=='PCOS').sum() if col=='num_follicles' else df.loc[df.group=='PCOS','image'].nunique())} images)",
                                              f"control\n(n={int((df.group=='control').sum() if col=='num_follicles' else df.loc[df.group=='control','image'].nunique())} images)"])
    ax.set_xlim(-.6, 1.8); ax.set_ylabel(ylab); ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(length=0)
axes[1].text(.99, .98, "control: images with ≥1 follicle only", transform=axes[1].transAxes, ha="right", va="top", fontsize=8, color=SUB)
h = [Line2D([0], [0], marker="o", ls="", color=C[g], alpha=.8, label=g) for g in C]
fig.legend(handles=h, loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(.98, 1.0))
fig.text(.01, .005, "Dot = one image/follicle; bar = interquartile range; ring = median. Annotated boxes, 298 images; units are pixels (300×300 px images, no calibration).",
         fontsize=7.5, color=SUB)
fig.tight_layout(rect=(0, .03, 1, .97)); fig.savefig(f"{out}/fig_pcos_vs_control.png", dpi=200)
