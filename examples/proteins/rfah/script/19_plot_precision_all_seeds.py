"""MSA Transformer contact precision against cluster size for every seed.

The panels of Figure 3b,e for all seeds: for each seed, one panel per cluster (the n
sequences at either end of its Δ ranking), with the precision of the top-L contacts
against each reference state (solid) and the mean and standard deviation over random
subsets of the same size (dashed, shaded), from the contact_precision_vs_size.csv files
of 08_plot_contact_precision.py. Two seeds per row, in --order; --groups adds a label
per seed to the panel titles.

With --align_to, the clusters are relabelled so that cluster 0 of every seed is the end
matching that seed's cluster 0.

Writes output/<run>/seed_summary/contact_precision_all_seeds.{png,pdf}.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from run_options import MIXTURE

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--order", type=int, nargs="+", default=list(range(10)))
parser.add_argument("--groups", nargs="*", default=[], help="seed:label pairs")
parser.add_argument(
    "--seed_groups",
    nargs="*",
    default=[],
    help='groups of seeds, e.g. "2 3" "4 5 7 9", laid out with a gap between groups'
    " (default: --order, no gaps)",
)
parser.add_argument(
    "--align_to",
    type=int,
    help="relabel each seed's components so that its Δ ranking agrees with this"
    " seed's (cluster 0 of every seed is then the end matching this seed's cluster 0)",
)
parser.add_argument(
    "--flips",
    help="a table of seed and flip columns (37_orient_by_family.py) giving the"
    " relabelling of every seed's components; overrides --align_to",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)
group = dict(x.split(":", 1) for x in args.groups)
COLORS = ["tab:blue", "tab:orange"]


def alignment_flips(run, align_to):
    """Per seed, 1 if its components are to be swapped so that its Δ ranking agrees
    with that of seed align_to (positive Spearman correlation), else 0; from
    output/<run>/phylogeny/delta_by_seed.tsv of 12_tree_stats.py."""
    from scipy.stats import spearmanr

    with open(f"./output/{run}/phylogeny/delta_by_seed.tsv") as f:
        header = f.readline().rstrip("\n").split("\t")
        vals = np.array(
            [[float(x) for x in ln.split("\t")[1:]] for ln in f if ln.strip()]
        )
    seeds = [int(h.replace("delta_seed", "")) for h in header[1:]]
    ref = vals[1:, seeds.index(align_to)]
    return {s: int(spearmanr(vals[1:, i], ref)[0] < 0) for i, s in enumerate(seeds)}


def read_flips(path):
    """Per seed, 1 if its components are to be swapped, from a seed/flip table."""
    import pandas as pd

    t = pd.read_csv(path, sep="\t")
    return dict(zip(t["seed"].astype(int), t["flip"].astype(int)))


flip = (
    read_flips(args.flips)
    if args.flips
    else alignment_flips(run, args.align_to) if args.align_to is not None else {}
)

seeds_per_row = 2
seed_groups = [[int(x) for x in g.split()] for g in args.seed_groups] or [
    list(args.order)
]
## rows of seeds, each group starting a new row, with a spacer row between groups
row_seeds, heights, grid_row = [], [], []
for gi, g in enumerate(seed_groups):
    if gi:
        heights.append(0.03)
    for j in range(0, len(g), seeds_per_row):
        row_seeds.append(g[j : j + seeds_per_row])
        grid_row.append(len(heights))
        heights.append(1.0)
nrow = len(row_seeds)
fig = plt.figure(figsize=(17, 3.6 * sum(heights)))
gs = fig.add_gridspec(len(heights), 2 * seeds_per_row, height_ratios=heights)
axes = np.empty((nrow, 2 * seeds_per_row), dtype=object)
for r in range(nrow):
    for c in range(2 * seeds_per_row):
        kw = {"sharex": axes[0, 0], "sharey": axes[0, 0]} if r or c else {}
        axes[r, c] = fig.add_subplot(gs[grid_row[r], c], **kw)
        if r < nrow - 1:
            axes[r, c].tick_params(labelbottom=False)
        if c:
            axes[r, c].tick_params(labelleft=False)
place = {s: (r, j) for r, row in enumerate(row_seeds) for j, s in enumerate(row)}
states = None
for s, (row_i, col_i) in place.items():
    with open(f"./output/{run}/seed_{s}/contact_precision_vs_size.csv") as f:
        rows = list(csv.DictReader(f))
    if states is None:
        states = list(dict.fromkeys(r["state"] for r in rows))
    ns = sorted({int(r["n"]) for r in rows})

    def curve(kind, state, key="precision", rows=rows, ns=ns):
        return np.array(
            [
                next(
                    float(r[key])
                    for r in rows
                    if r["set"] == kind and r["state"] == state and int(r["n"]) == n
                )
                for n in ns
            ]
        )

    for k in (0, 1):
        ax = axes[row_i, col_i * 2 + k]
        for state, color in zip(states, COLORS):
            m, sd = curve("random", state), curve("random", state, "std")
            ax.fill_between(ns, m - sd, m + sd, color=color, alpha=0.15, lw=0)
            ax.plot(ns, m, "--", color=color, alpha=0.7, lw=2)
            raw = k ^ flip.get(s, 0)  ## the cluster as fitted
            ax.plot(ns, curve(f"cluster_{raw}", state), "o-", color=color, lw=2.5, ms=5)
        label = f" ({group[str(s)]})" if str(s) in group else ""
        ax.set_title(f"seed {s}, cluster {k}{label}", fontsize=20)
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 1)
        ## label sizes 4, 64 and 1024 only, so that the labels do not overlap
        ax.set_xticks(ns, [f"{n:g}" if int(np.log2(n)) % 4 == 2 else "" for n in ns])
        ax.tick_params(labelsize=16)
for ax in axes[-1]:
    ax.set_xlabel("Cluster size $n$", fontsize=20)
## hide the panels left empty by groups with an odd number of seeds
for ax in axes.flat:
    if not ax.lines:
        ax.set_visible(False)
fig.supylabel("Precision of top-$L$ contacts", fontsize=22)
handles = [
    plt.Line2D([], [], color=c, marker="o", lw=2.5, label=st)
    for st, c in zip(states, COLORS)
] + [
    plt.Line2D([], [], color=c, ls="--", lw=2, label=f"{st} (random)")
    for st, c in zip(states, COLORS)
]
fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=20, frameon=False)
fig.tight_layout(rect=(0.01, 0.04, 1, 1))
out = f"./output/{run}/seed_summary/contact_precision_all_seeds"
os.makedirs(os.path.dirname(out), exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=200)
print(f"Saved {out}.{{png,pdf}}")
