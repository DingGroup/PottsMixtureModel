"""Δ against identity to the query, one panel per seed.

For every sequence of the filtered MSA, plots its component preference Δ = G_0 - G_1
(output/<run>/phylogeny/delta_by_seed.tsv, from 12_tree_stats.py) against its identity
to the query (the fraction of the query's non-gap positions with the same residue).
Each panel is oriented so that up is one end of the ranking: the end whose clusters
give the first reference state (--gs_sides seed:side, side 0 being the low-Δ end), or,
for a seed with no such end, the end correlated positively with identity to the
query. With --align_to, up is instead, for every seed, the end of its cluster 0 after
its components are relabelled so that its ranking agrees with that seed's. The clusters of --cluster_sizes sequences at the upper end are highlighted, the
query is starred, and the Spearman correlation of the upward preference with identity
is given in the panel title.

Writes output/<run>/phylogeny/delta_vs_identity.{png,pdf}.
"""

import argparse
import pickle

import matplotlib.pyplot as plt
import numpy as np
from run_options import MIXTURE
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument(
    "--order", type=int, nargs="+", default=list(range(10)), help="panel order"
)
parser.add_argument(
    "--gs_sides",
    nargs="*",
    default=[],
    help="seed:side pairs, the end of the ranking whose clusters give the first state",
)
parser.add_argument(
    "--groups", nargs="*", default=[], help="seed:label pairs shown in panel titles"
)
parser.add_argument("--cluster_sizes", type=int, nargs=2, default=[32, 128])
parser.add_argument("--ncol", type=int, default=4, help="panels per row")
parser.add_argument(
    "--rows",
    nargs="*",
    default=[],
    help='one row of panels per group of seeds, e.g. "2 3" "4 5 7 9" (overrides --order)',
)
parser.add_argument(
    "--align_to",
    type=int,
    help="relabel each seed's components so that its Δ ranking agrees with this"
    " seed's (cluster 0 of every seed is then the end matching this seed's cluster 0)",
)
parser.add_argument(
    "--no_rho",
    action="store_true",
    help="leave the Spearman correlation with identity out of the panel titles",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)
gs_side = {int(a): int(b) for a, b in (x.split(":") for x in args.gs_sides)}
group = dict(x.split(":", 1) for x in args.groups)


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


with open(f"./output/{run}/phylogeny/delta_by_seed.tsv") as f:
    header = f.readline().rstrip("\n").split("\t")
    rows = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
D = np.array([[float(x) for x in r[1:]] for r in rows])
seeds = [int(h.replace("delta_seed", "")) for h in header[1:]]
with open("./output/msa.pkl", "rb") as f:
    X = np.asarray(pickle.load(f)["msa"])
assert len(X) == len(D)
q = X[0]
identity = ((X == q) & (q != 0)).sum(1) / (q != 0).sum()

small, large = args.cluster_sizes
flip = alignment_flips(run, args.align_to) if args.align_to is not None else {}
## grid positions (row, column) of the seeds
if args.rows:
    rows_of = [[int(x) for x in r.split()] for r in args.rows]
    place = {s: (i, j) for i, r in enumerate(rows_of) for j, s in enumerate(r)}
    nrow, ncol = len(rows_of), max(len(r) for r in rows_of)
else:
    ncol = args.ncol
    nrow = int(np.ceil(len(args.order) / ncol))
    place = {s: divmod(i, ncol) for i, s in enumerate(args.order)}
fig, axes = plt.subplots(
    nrow, ncol, figsize=(4.8 * ncol, 4.5 * nrow), sharex=True, squeeze=False
)
used = set(place.values())
for s, (i, j) in place.items():
    ax = axes[i, j]
    d = D[:, seeds.index(s)]
    if args.align_to is not None:
        ## up is the end of cluster 0 after relabelling to agree with --align_to
        up = -d if flip[s] == 0 else d
    elif s in gs_side:
        up = -d if gs_side[s] == 0 else d
    else:
        up = -d if spearmanr(-d[1:], identity[1:])[0] > 0 else d
    rho = spearmanr(up[1:], identity[1:])[0]
    y = up
    order = np.argsort(-up[1:]) + 1  ## query excluded from the clusters
    ax.scatter(
        identity[1:], y[1:], s=3, color="0.35", alpha=0.45, lw=0, rasterized=True
    )
    ax.scatter(
        identity[order[small:large]], y[order[small:large]], s=8, color="#9ecae1", lw=0
    )
    ax.scatter(identity[order[:small]], y[order[:small]], s=10, color="#08519c", lw=0)
    ax.plot(identity[0], y[0], "*", ms=14, color="black", mec="black", mew=0.8)
    title = (
        f"seed {s}"
        + (f" ({group[str(s)]})" if str(s) in group else "")
        + (
            ""
            if args.no_rho
            else (f"\nρ = {rho:+.2f}" if str(s) in group else f", ρ = {rho:+.2f}")
        )
    )
    ax.set_title(title, fontsize=24)
    ax.tick_params(labelsize=19)
## x labels on the lowest panel of each column (a column may end above the last row)
bottom = [
    axes[max(r for r in range(nrow) if (r, c) in used), c]
    for c in range(ncol)
    if any((r, c) in used for r in range(nrow))
]
for ax in bottom:
    ax.tick_params(labelbottom=True)
    ax.set_xlabel("Identity to query", fontsize=24)
fig.supylabel("Component preference (Δ, sign set per seed)", fontsize=24)
spare = [axes[i, j] for i in range(nrow) for j in range(ncol) if (i, j) not in used]
for ax in spare:
    ax.axis("off")
handles = [
    plt.Line2D(
        [],
        [],
        ls="",
        marker="o",
        ms=11,
        color="#08519c",
        label=f"cluster, n = {small}",
    ),
    plt.Line2D(
        [],
        [],
        ls="",
        marker="o",
        ms=11,
        color="#9ecae1",
        label=f"cluster, n = {large}",
    ),
    plt.Line2D(
        [], [], ls="", marker="*", ms=20, color="black", mec="black", label="query"
    ),
]
if len(spare):
    ## the legend fills the empty panels at the end of the last row
    spare[0].legend(
        handles=handles,
        loc="center left" if len(spare) > 1 else "center",
        fontsize=24,
        frameon=False,
        handletextpad=0.4,
        labelspacing=1.2,
    )
    fig.tight_layout()
else:
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=24,
        frameon=False,
        columnspacing=2.5,
        handletextpad=0.4,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
out = f"./output/{run}/phylogeny/delta_vs_identity"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=200)
print(f"Saved {out}.{{png,pdf}}")
