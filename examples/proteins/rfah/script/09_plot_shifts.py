"""Correlation of SPARTA+ and measured backbone chemical shifts of the RfaH CTD.

For each figure set below, one figure per kind of shift: the measured shifts of
state B (BMRB 52719, the transient state) against those SPARTA+ predicts from each
model (09_predict_shifts.py), one panel per atom (N, CA, CB, C'). The raw version
compares the shifts themselves; the secondary version subtracts the random-coil
shift from both axes (see nmr_shifts.py), so R reflects the structure rather than
the residue types. RMSE is the same in the two.

Each point is a residue, coloured by the secondary structure DSSP assigns it in its
model (nmr_shifts.secondary_structure): helix, strand or neither.

Every model is plotted and scored on its own, with no averaged series. A panel
gives the median R and RMSE over the models of the set, or the model's own R and
RMSE for a set of one. Both axes share limits and ticks, so the identity line is at
45 degrees.

Writes ``output/<run>/seed_<seed>/nmr/sparta_vs_52719-<set>-{raw,secondary}.*``,
where <set> is the model's label for a set of one and the number of models otherwise.
"""

import argparse
import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from nmr_shifts import (
    SS_COLORS,
    SS_NAMES,
    models,
    paired_shifts,
    pred_tab,
    read_bmrb,
    read_sparta,
    secondary_structure,
)
from run_options import MIXTURE
from scipy import stats

## shared style file at examples/presentation.mplstyle
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)

## the models of each set of figures, by label (nmr_shifts.MODELS); for seed 9: the
## active state, the two folds of the intermediate, the main-text model and
## intermediate_state_1.pdb, and the autoinhibited state; then the main-text model
## on its own
FIGURE_SETS = {
    9: [
        ["nat 50_0 r1", "sim 475_1 r1", "sim 475_1 r2", "nat 1000_0 r1"],
        ["sim 475_1 r1"],
    ],
}

## (BMRB and SPARTA+ atom name, axis label), one panel each
PANELS = [
    ("N", r"$^{15}$N"),
    ("CA", r"$^{13}$C$\alpha$"),
    ("CB", r"$^{13}$C$\beta$"),
    ("C", r"$^{13}$C'"),
]

parser = argparse.ArgumentParser(
    description="Plot SPARTA+ vs measured chemical shifts of the RfaH CTD"
)
parser.add_argument(
    "--seed", type=int, required=True, help="random seed of the PottsMix run"
)
parser.add_argument(
    "--no_dssp",
    action="store_true",
    help="draw all points in one color, without the DSSP secondary-structure coloring",
)
parser.add_argument(
    "--no_title", action="store_true", help="omit the figure title and the panel titles, which repeat the axis labels (SI figure)"
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

nmr_dir = f"./output/{MIXTURE.dir_name(args)}/seed_{args.seed}/nmr"
if args.seed not in FIGURE_SETS:
    raise SystemExit(f"no figure sets for seed {args.seed}; add them to FIGURE_SETS")
known = {label for label, _, _ in models(args.seed)}
exp = read_bmrb("./data/bmr52719_3.str")


def plot_set(labels, secondary):
    preds = [read_sparta(pred_tab(nmr_dir, label)) for label in labels]
    ss = [secondary_structure(nmr_dir, label)[0] for label in labels]
    ncols = 2
    nrows = math.ceil(len(PANELS) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(6 * ncols, 5.5 * nrows), squeeze=False
    )
    sym = r"$\Delta\delta$" if secondary else r"$\delta$"
    kind = "secondary shift" if secondary else "raw shift"
    print(f"\n=== {', '.join(labels)}: {kind} ===")
    print(f"{'atom':<5} {'model':<14} {'n':>4} {'R':>7} {'RMSE (ppm)':>11}")

    for ax, (atom, atom_label) in zip(axes.flat, PANELS):
        rs, rmses, points = [], [], []
        for label, pred, ss_model in zip(labels, preds, ss):
            x, y, res = paired_shifts(pred, exp, atom, secondary, residues=True)
            r = stats.pearsonr(x, y)[0]
            rmse = np.sqrt(np.mean((y - x) ** 2))
            print(f"{atom:<5} {label:<14} {len(x):>4} {r:>7.3f} {rmse:>11.3f}")
            rs.append(r)
            rmses.append(rmse)
            points.append((x, y))
            colors = (
                "0.3" if args.no_dssp else [SS_COLORS[ss_model[r]] for r in res]
            )
            ax.scatter(x, y, s=48, alpha=0.6, c=colors)

        ## one pair of limits and ticks for both axes, spanning every point
        all_xy = np.concatenate([np.concatenate(p) for p in points])
        lo, hi = all_xy.min(), all_xy.max()
        pad = (hi - lo) * 0.05
        lim = [lo - pad, hi + pad]
        ax.plot(lim, lim, "k--", linewidth=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_yticks(ax.get_xticks())
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal", adjustable="box")

        ax.set_xlabel(f"Experimental {sym} {atom_label} (ppm)", fontsize=18)
        ax.set_ylabel(f"Computed {sym} {atom_label} (ppm)", fontsize=18)
        if not args.no_title:
            ax.set_title(atom_label, fontsize=12)
        ax.tick_params(labelsize=17)
        ax.text(
            0.03,
            0.97,
            f"R={np.median(rs):.2f}\nRMSE={np.median(rmses):.1f} ppm",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=15,
        )
        print()

    for ax in axes.flat[len(PANELS) :]:
        ax.set_visible(False)

    who = (
        labels[0]
        if len(labels) == 1
        else f"{len(labels)} models (R, RMSE: median over models)"
    )
    if not args.no_title:
        fig.suptitle(
            f"SPARTA+ predicted vs BMRB 52719 (state B)\n{kind} -- {who}",
            fontsize=13,
            y=1.01,
        )
    fig.tight_layout()
    handles = [Patch(color=SS_COLORS[k], label=SS_NAMES[k]) for k in SS_COLORS]
    if args.no_dssp:
        pass  ## no coloring, so no legend
    elif args.no_title:
        ## SI figure: inside the top-right panel, in its empty lower-right corner
        axes.flat[1].legend(
            handles=handles,
            title="DSSP, in the model",
            loc="lower right",
            frameon=False,
            fontsize=12,
            title_fontsize=12,
        )
    else:
        fig.legend(
            handles=handles,
            title="DSSP, in the model",
            loc="upper left",
            bbox_to_anchor=(1.0, 0.95),
            frameon=False,
            fontsize=13,
            title_fontsize=13,
        )
    tag = labels[0].replace(" ", "_") if len(labels) == 1 else f"{len(labels)}models"
    out_prefix = (
        f"{nmr_dir}/sparta_vs_52719-{tag}-{'secondary' if secondary else 'raw'}"
    )
    ## EPS has no alpha channel, so the semi-transparent markers come out opaque
    ## there; the PDF keeps the figure as drawn
    for ext in ("png", "pdf", "eps"):
        fig.savefig(f"{out_prefix}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_prefix}.{{png,pdf,eps}}")


for labels in FIGURE_SETS[args.seed]:
    unknown = [label for label in labels if label not in known]
    if unknown:
        raise SystemExit(f"not in nmr_shifts.MODELS[{args.seed}]: {unknown}")
    for secondary in (False, True):
        plot_set(labels, secondary)
