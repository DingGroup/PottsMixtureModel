"""Δ of one seed against Δ of another, colored by identity to the query.

For every sequence of the filtered MSA, plots the component preference of --seeds[1] against
that of --seeds[0] (output/<run>/phylogeny/delta_by_seed.tsv, from 12_tree_stats.py),
each oriented as in 18_plot_delta_vs_identity.py with --align_to: up (right) is the end
of the seed's cluster 0 after its components are relabelled so that its ranking agrees
with that of seed --align_to. Points are colored by identity to the query (the fraction
of the query's non-gap positions with the same residue), and the query is starred.
Prints, and gives in the panel, the Spearman correlation and the fraction of sequences
on the same side of Δ = 0, for the sequences below and at or above --ident_cut.

Writes output/<run>/phylogeny/delta_seed<a>_vs_seed<b>.{png,pdf,eps}.
"""

import argparse
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
from run_options import MIXTURE
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument("--seeds", type=int, nargs=2, default=[3, 9])
parser.add_argument("--align_to", type=int, default=3)
parser.add_argument("--ident_cut", type=float, default=0.7)
parser.add_argument(
    "--compact",
    action="store_true",
    help="a small square panel without color bar, with short labels; writes"
    " delta_seed<a>_vs_seed<b>_compact.*",
)
parser.add_argument(
    "--tight", action="store_true", help="save with a tight bounding box"
)
parser.add_argument(
    "--short_text",
    action="store_true",
    help="leave the numbers of sequences out of the correlation text",
)
parser.add_argument(
    "--font_scale", type=float, default=1.0, help="multiply every font size by this"
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

with open(f"./output/{run}/phylogeny/delta_by_seed.tsv") as f:
    header = f.readline().rstrip("\n").split("\t")
    rows = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
col = {h: i for i, h in enumerate(header)}
delta = {
    s: np.array([float(r[col[f"delta_seed{s}"]]) for r in rows])
    for s in range(len(header) - 1)
}
ref = delta[args.align_to][1:]
pref = {}
for s in args.seeds:
    ## up = the cluster-0 end (low Δ), of the components as relabelled to agree with
    ## seed --align_to
    flipped = spearmanr(delta[s][1:], ref)[0] < 0
    pref[s] = delta[s] if flipped else -delta[s]

with open("./output/msa.pkl", "rb") as f:
    X = np.asarray(pickle.load(f)["msa"])
q = X[0]
identity = ((X == q) & (q != 0)).sum(1) / (q != 0).sum()

a, b = args.seeds
x, y = pref[a], pref[b]
rest = np.arange(len(x)) > 0
far = rest & (identity < args.ident_cut)
near = rest & (identity >= args.ident_cut)


def stats(k):
    return spearmanr(x[k], y[k])[0], np.mean((x[k] > 0) == (y[k] > 0))


plt.rcParams.update({"font.size": 16})
fig, ax = plt.subplots(figsize=(4.8, 4.8) if args.compact else (7.6, 6.4))
order = np.argsort(identity[rest])
sc = ax.scatter(
    x[rest][order],
    y[rest][order],
    c=identity[rest][order],
    cmap="Greys",
    vmin=0.1,
    vmax=0.9,
    s=9,
    lw=0,
)
ax.plot(x[0], y[0], "*", ms=20, color="black", zorder=5)
ax.axhline(0, color="0.5", lw=0.8, ls="--", zorder=0)
ax.axvline(0, color="0.5", lw=0.8, ls="--", zorder=0)
if args.compact:
    ax.set_box_aspect(1)
    ax.set_xlabel(f"Δ, seed {a}", fontsize=18 * args.font_scale)
    ax.set_ylabel(f"Δ, seed {b}", fontsize=18 * args.font_scale)
else:
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Identity to query", fontsize=18 * args.font_scale)
    cb.ax.tick_params(labelsize=14 * args.font_scale)
    ax.set_xlabel(f"Component preference Δ, seed {a}", fontsize=18 * args.font_scale)
    ax.set_ylabel(f"Component preference Δ, seed {b}", fontsize=18 * args.font_scale)
ax.tick_params(labelsize=14 * args.font_scale)
lines = []
for label, k in (
    (f"identity < {args.ident_cut:g}", far),
    (f"identity ≥ {args.ident_cut:g}", near),
):
    rho, same = stats(k)
    lines.append(
        f"{label}: ρ = {rho:.2f}"
        if args.compact or args.short_text
        else f"{label} (n = {k.sum():,}): ρ = {rho:.2f}"
    )
    print(f"{label}: n = {k.sum()}, Spearman {rho:.2f}, same side {same:.0%}")
ax.text(
    0.97,
    0.03,
    "\n".join(lines),
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=(12 if args.compact else 14) * args.font_scale,
)
fig.tight_layout()
out = f"./output/{run}/phylogeny/delta_seed{a}_vs_seed{b}" + (
    "_compact" if args.compact else ""
)
os.makedirs(os.path.dirname(out), exist_ok=True)
for ext in ("png", "pdf", "eps"):
    fig.savefig(f"{out}.{ext}", dpi=300, **({"bbox_inches": "tight"} if args.tight else {}))
print(f"Saved {out}.{{png,pdf,eps}}")
