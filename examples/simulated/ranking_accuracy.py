"""How well the Potts and independent-site mixtures rank the simulated sequences.

For each simulation (the standard two-state example and the coupling-only one) and
each model (the selected Potts mixture fit, and the independent-site mixture refitted
by EM), compares the fitted component preference Δ(x) = G_0(x) - G_1(x) of every validation
sequence with its true preference Δ_true(x) = E_0(x) - E_1(x) under the generating
parameters (the true free energies and weights only shift Δ_true: the shift is estimated from
the labelled training sequences, so that Δ_true = 0 is the Bayes-optimal boundary, and
the Bayes-optimal accuracy is reported). Reports the Spearman correlation over all sequences, within each true
component (the order that decides which sequences enter a cluster of a given size),
and over the --n_boundary sequences nearest the true boundary, and the clustering
accuracy against the true labels. The components of each model are labelled so that the correlation is
positive.

Run from examples/simulated. Writes ranking_accuracy.tsv, ranking_accuracy.{png,pdf,eps}
(fitted against true Δ, colored by true component, 2 x 2) and
ranking_accuracy_row.{png,pdf,eps} (the same as one row; IS mixture, the
independent-site mixture). Figure 1 itself, with this row as panels i-k, is drawn by
plot_figure1.py.
"""

import argparse
import os

import matplotlib.pyplot as plt
from mixture_comparison import LEGEND, draw_ranking, ranking_panels

plt.style.use(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../presentation.mplstyle")
)
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--n_boundary", type=int, default=1000)
args = parser.parse_args()
rows, panels = ranking_panels(args.n_boundary)

## 2 x 2: rows, simulations; columns, models
fig, axes = plt.subplots(
    2, 2, figsize=(10.5, 10), gridspec_kw={"hspace": 0.4, "wspace": 0.3}
)
for ax, panel in zip(axes.ravel(), panels):
    r = panel[3]
    draw_ranking(ax, panel, f"{r['model']}\n({r['simulation']} simulation)", 15)
axes[0, 0].legend(handles=LEGEND, loc="lower right", fontsize=12)
for ext in ("png", "pdf", "eps"):
    fig.savefig(f"ranking_accuracy.{ext}", dpi=300, bbox_inches="tight")

## one row, as the bottom row of the two-state summary figure (Figure 1), at its size
## and spacing (05_plot_pottsmix.py: 20 x 9 in for two rows of four): i and j, the
## standard simulation (that of panels a-h); k, the coupling-only one, its two models
## side by side. The model is named on the y axis.
fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), gridspec_kw={"wspace": 0.45})
short = {"Potts mixture": "Potts mixture", "independent-site mixture": "IS mixture"}
for ax, panel in zip(axes, panels):
    draw_ranking(ax, panel, None, 17)
    ax.set_ylabel(rf"$\Delta(x)$, {short[panel[3]['model']]}")
for ax, letter in zip(axes[:3], "ijk"):
    ax.text(
        -0.27,
        1.04,
        letter,
        transform=ax.transAxes,
        fontsize=20,
        fontweight="bold",
        va="bottom",
        ha="left",
    )
axes[0].legend(
    handles=LEGEND, loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize="x-small"
)
for ext in ("png", "pdf", "eps"):
    fig.savefig(f"ranking_accuracy_row.{ext}", dpi=300, bbox_inches="tight")

cols = list(rows[0])
with open("ranking_accuracy.tsv", "w") as f:
    f.write("\t".join(cols) + "\n")
    f.writelines(
        "\t".join(f"{v:.4f}" if isinstance(v, float) else v for v in row.values())
        + "\n"
        for row in rows
    )
print("\t".join(cols))
for row in rows:
    print("\t".join(f"{v:.3f}" if isinstance(v, float) else v for v in row.values()))
print("Saved ranking_accuracy.{tsv,png,pdf,eps} and ranking_accuracy_row.{png,pdf,eps}")
