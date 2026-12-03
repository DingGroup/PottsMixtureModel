"""Paralog-family controls of the Δ cluster of seed --seed (side --side), for the SI.

(a) AF2, as a grid of cells over cluster sizes --sizes. Rows 1 to 3, the ranked arms of
30_family_controls.py, one prediction per size: the Δ cluster (the first n sequences of
the ranking), the first n NusG sequences of the ranking, and the first n sequences that
are not NusG; each cell gives the state of the top-ranked prediction (Active,
Autoinhibited, Transient, or "–" for none, within the 3 Å cutoff of
14_summarize_af2_controls.py) and its mean pLDDT. Rows 4 to 6, the drawn arms: n NusG
sequences, n RfaH sequences, and n sequences of the whole MSA, each drawn at random (the
family-matched arm of 30_family_controls.py is left out); each cell gives the number of draws whose top-ranked prediction is in the
active state, with the number of those with mean pLDDT >= --plddt in parentheses.
Cells are shaded by the state (ranked arms) or by the fraction active (drawn arms).

(b) MSA Transformer: precision of the top-L contacts against all the contacts of the
active and of the autoinhibited state, for n = 8, ..., 1024, for the ranked arms (lines)
and the drawn arms (mean, with +-1 standard deviation bands).

Reads output/<run>/seed_<seed>/fold/family/af2_family_side<side>.csv and
output/<run>/seed_<seed>/identity_baseline/msat_family.csv, and writes
output/<run>/seed_<seed>/fold/family/family_controls.{pdf,png,eps}.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from run_options import MIXTURE

plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seed", type=int, default=9)
parser.add_argument("--side", type=int, default=0)
parser.add_argument(
    "--sizes", type=int, nargs="+", default=[25, 50, 100, 150, 250, 400]
)
parser.add_argument("--plddt", type=float, default=70.0)
parser.add_argument(
    "--af2_only",
    action="store_true",
    help="draw the AF2 grid alone, without the MSA Transformer panel (b)",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

fam_dir = f"./output/{run}/seed_{args.seed}/fold/family"
af2 = pd.read_csv(f"{fam_dir}/af2_family_side{args.side}.csv")
msat = (
    None
    if args.af2_only
    else pd.read_csv(
        f"./output/{run}/seed_{args.seed}/identity_baseline/msat_family.csv"
    )
)

RANKED = [
    ("delta", "Δ cluster", "black"),
    ("delta_nusg", "Δ ranking, NusG only", "tab:green"),
    ("delta_nonusg", "Δ ranking, NusG removed", "tab:red"),
]
DRAWN = [
    ("nusg_random", "random NusG", "tab:cyan"),
    ("rfah_random", "random RfaH", "tab:pink"),
    ("random", "random", "tab:gray"),
]
STATE_COLOR = {
    "Active": "tab:blue",
    "Autoinhibited": "tab:orange",
    "Transient": "tab:green",
}
SHORT = {"Active": "Active", "Autoinhibited": "Autoinh.", "Transient": "Transient"}


def shade(color, f):
    return 1 - 0.8 * f * (1 - np.array(to_rgb(color)))


sizes = args.sizes
nr, nc = len(RANKED) + len(DRAWN), len(sizes)
img = np.ones((nr, nc, 3))
text = [["" for _ in range(nc)] for _ in range(nr)]
dark = np.zeros((nr, nc), dtype=bool)
for i, (arm, _, _) in enumerate(RANKED):
    for j, n in enumerate(sizes):
        d = af2[(af2.arm == arm) & (af2.n == n)]
        if d.empty:
            text[i][j] = "n/a"
            continue
        st, pl = d.state.iloc[0], float(d.plddt.iloc[0])
        text[i][j] = f"{SHORT.get(st, '–')}\n{pl:.0f}"
        if st in STATE_COLOR:
            img[i, j] = shade(STATE_COLOR[st], 1 if pl >= args.plddt else 0.45)
            dark[i, j] = pl >= args.plddt
for i, (arm, _, _) in enumerate(DRAWN, start=len(RANKED)):
    for j, n in enumerate(sizes):
        d = af2[(af2.arm == arm) & (af2.n == n)]
        if d.empty:
            text[i][j] = "n/a"
            continue
        hit = d[d.state == "Active"]
        conf = int((hit.plddt >= args.plddt).sum())
        f = len(hit) / len(d)
        img[i, j] = shade("tab:blue", f)
        dark[i, j] = f > 0.6
        text[i][j] = f"{len(hit)}/{len(d)}" + (f"\n({conf})" if len(hit) else "")
    print(f"{arm:12s} " + "  ".join(f"{n}:{text[i][j].split()[0]}" for j, n in enumerate(sizes)))

if args.af2_only:
    fig, ax = plt.subplots(figsize=(13, 6.2))
else:
    fig = plt.figure(figsize=(13, 11.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.32, wspace=0.28)
    ax = fig.add_subplot(gs[0, :])
ax.imshow(img, aspect="auto")
for i in range(nr):
    for j in range(nc):
        ax.text(
            j,
            i,
            text[i][j],
            ha="center",
            va="center",
            fontsize=13,
            color="white" if dark[i, j] else "black",
        )
ax.set_xticks(range(nc), [str(n) for n in sizes])
ax.set_yticks(range(nr), [lab for _, lab, _ in RANKED] + [lab for _, lab, _ in DRAWN])
ax.xaxis.tick_top()
ax.set_xlabel("Cluster size $n$")
ax.xaxis.set_label_position("top")
ax.axhline(len(RANKED) - 0.5, color="black", lw=1.5)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
if not args.af2_only:
    ax.text(-0.33, 1.08, "a", transform=ax.transAxes, fontsize=26, fontweight="bold")

for k, (state, title) in enumerate([] if args.af2_only else
    [("Active", "Active state"), ("Autoinhibited", "Autoinhibited state")]
):
    bx = fig.add_subplot(gs[1, k])
    col = f"{state}_all"
    for arm, lab, c in DRAWN:
        g = msat[msat.arm == arm].groupby("n")[col].agg(["mean", "std"])
        bx.plot(g.index, g["mean"], color=c, ls="--", lw=1.5, label=lab)
        bx.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=c, alpha=0.15, lw=0)
    for arm, lab, c in RANKED:
        g = msat[msat.arm == arm].sort_values("n")
        bx.plot(g.n, g[col], color=c, marker="o", ms=5, lw=2, label=lab)
    bx.set_xscale("log", base=2)
    bx.set_xticks([8, 32, 128, 512], ["8", "32", "128", "512"])
    bx.set_xlabel("Cluster size $n$")
    bx.set_ylabel("Top-$L$ precision")
    bx.set_title(title)
    bx.set_ylim(0, 1)
    if k == 0:
        bx.text(-0.25, 1.08, "b", transform=bx.transAxes, fontsize=26, fontweight="bold")
if not args.af2_only:
    handles, labels = bx.get_legend_handles_labels()
    order = [labels.index(lab) for _, lab, _ in RANKED + DRAWN]
    fig.legend(
        [handles[o] for o in order],
        [labels[o] for o in order],
        loc="lower center",
        ncol=4,
        fontsize=12,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )
out = f"{fam_dir}/family_controls"
for ext in ("pdf", "png", "eps"):
    fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
print(f"Saved {out}.{{pdf,png,eps}}")
