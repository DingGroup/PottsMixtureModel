"""Per-residue errors of the SPARTA+ secondary shifts of the intermediate-state models.

For each model below, the error of its predicted secondary shift against the one
measured for state B (BMRB 52719, the transient state), Ddelta_pred - Ddelta_exp,
residue by residue along the CTD construct, for CA and C'; the same random-coil value
is subtracted from both shifts, so the error equals that of the raw shifts. Each bar
is coloured by the secondary structure of its residue in the model, assigned by DSSP
(pydssp) on the construct SPARTA+ was given (09_predict_shifts.py): helix, strand or
neither.
Residues with no measured shift, or no random-coil value, have no bar.

Writes ``output/<run>/seed_<seed>/nmr/shift_errors_vs_52719.{png,pdf,eps}``.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from nmr_shifts import (
    CONSTRUCT_FIRST,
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

## shared style file at examples/presentation.mplstyle
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)

## the intermediate-state models, by label (nmr_shifts.MODELS), with the name shown
## in the figure and their colour; for seed 9 the main-text model,
## data/intermediate_state_2.pdb (rank 1 of the 475-sequence sub-MSA). Listing
## several draws their bars side by side
INTERMEDIATES = {
    9: [
        ("sim 475_1 r1", "Rank 1", "#2a9d5c"),
    ],
}

## (BMRB and SPARTA+ atom name, axis label)
ATOMS = [("CA", "Cα"), ("C", "C′")]

parser = argparse.ArgumentParser(
    description="Plot per-residue secondary-shift errors of the intermediate models"
)
parser.add_argument(
    "--seed", type=int, required=True, help="random seed of the PottsMix run"
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

nmr_dir = f"./output/{MIXTURE.dir_name(args)}/seed_{args.seed}/nmr"
if args.seed not in INTERMEDIATES:
    raise SystemExit(f"no intermediate models for seed {args.seed}; add them above")
known = {label for label, _, _ in models(args.seed)}
inters = INTERMEDIATES[args.seed]
unknown = [label for label, _, _ in inters if label not in known]
if unknown:
    raise SystemExit(f"not in nmr_shifts.MODELS[{args.seed}]: {unknown}")

exp = read_bmrb("./data/bmr52719_3.str")


def per_residue_errors(label, atom):
    """Residues, and Ddelta_pred - Ddelta_exp at each, of one model and atom against
    state B."""
    pred = read_sparta(pred_tab(nmr_dir, label))
    x, y, res = paired_shifts(pred, exp, atom, secondary=True, residues=True)
    return res, y - x


ss_by_model, seq = {}, None
for label, _, _ in inters:
    ss_by_model[label], seq = secondary_structure(nmr_dir, label)
residues = np.arange(CONSTRUCT_FIRST, CONSTRUCT_FIRST + len(seq))
## start at the first residue with a measured shift of state B
first_measured = min(r for r, (_, shifts) in exp.items() if {"CA", "C"} & set(shifts))

## sized for one column of a journal page, with fonts to match, in Nimbus Sans (a
## Helvetica clone); the Greek letters are plain text, so they come out upright in the
## same font rather than as italic math
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Nimbus Sans", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
    }
)
fig, axes = plt.subplots(
    len(ATOMS),
    1,
    figsize=(3.3, 1.0 * len(ATOMS) + 0.55),
    sharex=True,
    gridspec_kw={"hspace": 0.08},
)

## per-residue errors, every bar coloured by the secondary structure of its residue
## in the model; several models go side by side, with their names on their RMSEs
width = 0.8 / len(inters)
for ax, (atom, atom_label) in zip(axes, ATOMS):
    notes = []
    for k, (label, name, _) in enumerate(inters):
        rs, e = per_residue_errors(label, atom)
        rmse = np.sqrt(np.mean(e**2))
        ss = ss_by_model[label]
        ax.bar(
            rs + (k - (len(inters) - 1) / 2) * width,
            e,
            width=width,
            color=[SS_COLORS[ss[r]] for r in rs],
            lw=0,
        )
        notes.append(
            f"RMSE {rmse:.2f} ppm" if len(inters) == 1 else f"{name}: {rmse:.2f} ppm"
        )
        print(f"{atom:<3} {label:<14} n={len(e):3d}  RMSE {rmse:.2f} ppm", flush=True)
    ## top left, where the bars of the strands and coil stay low
    ax.text(
        0.01,
        0.97,
        "\n".join(notes),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6,
    )
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel(f"Δδ {atom_label} error\n(ppm)")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

## residue numbers labelled every 10, with a tick every 5; at one column there is no
## room for the one-letter sequence
for ax in axes[:-1]:
    ax.tick_params(axis="x", which="both", length=0)
ax = axes[-1]
ax.set_xlim(first_measured - 0.7, residues[-1] + 0.7)
ax.set_xticks([r for r in residues if r % 10 == 0])
ax.set_xticks([r for r in residues if r % 5 == 0 and r >= first_measured], minor=True)
ax.tick_params(axis="x", which="major", length=2.5)
ax.tick_params(axis="x", which="minor", length=1.5)
ax.set_xlabel("Residue")

fig.legend(
    handles=[Patch(color=SS_COLORS[k], label=SS_NAMES[k]) for k in SS_COLORS],
    loc="upper center",
    bbox_to_anchor=(0.5, 1.0),
    ncol=len(SS_COLORS),
    frameon=False,
    handlelength=1.0,
    handletextpad=0.4,
    columnspacing=1.2,
)
fig.subplots_adjust(top=0.88, left=0.18, right=0.99, bottom=0.15)

out_prefix = f"{nmr_dir}/shift_errors_vs_52719"
for ext in ("png", "pdf", "eps"):
    fig.savefig(f"{out_prefix}.{ext}", dpi=300, bbox_inches="tight")
print(f"Saved {out_prefix}.{{png,pdf,eps}}")
