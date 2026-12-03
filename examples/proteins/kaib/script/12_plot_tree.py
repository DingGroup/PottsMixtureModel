"""Circular tree of the MSA with the component preference Δ of chosen seeds around it.

Draws the tree of 12_iqtree.sh (or of 12_build_tree.py with --tree), midpoint-rooted,
as a circular phylogram; branches into clades with ultrafast-bootstrap support below
--min_support are drawn lighter. Outside it, one ring per seed shows Δ = G_0 - G_1 of
every sequence (output/<run>/phylogeny/delta_by_seed.tsv, from 12_tree_stats.py),
oriented so that blue (the color of the first reference state in Figure 3) is the
side of the component whose clusters give that state (--sides names that component per
seed: 0 if its clusters are the low-Δ end, 1 if the high-Δ end) and orange the other,
each followed by a thin ring marking that component's cluster of --cluster_size
sequences; then a ring of identity to the query and, with --phylum_ring, one of
phylum (the taxonomy also gives the number of phyla of the marked clade). An arc marks the
clade with the largest excess of first-state-side over other-side sequences for the
first seed. The query is marked with a star. Prints, per seed, the Fitch changes of
the split Δ < 0 over the tree, and the size and phyla of the marked clade.

Writes output/<run>/phylogeny/tree_delta.{png,pdf,eps}.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import yaml
from Bio import Phylo
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch, Wedge
from run_options import MIXTURE

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument("--seeds", type=int, nargs="+", default=[3, 9])
parser.add_argument(
    "--sides",
    type=int,
    nargs="+",
    default=[0, 1],
    help="per seed, the component whose clusters give the first reference state",
)
parser.add_argument("--cluster_size", type=int, default=128)
parser.add_argument(
    "--ind",
    nargs="*",
    default=[],
    help="solution:seed pairs: a ring of Δ of solution <solution> of"
    " 22_independent_site_mixture.py (in output/<run>/--ind_dir), with its cluster,"
    " right after that of Potts seed <seed>",
)
parser.add_argument("--ind_dir", default="independent_site_train")
parser.add_argument(
    "--ring_labels",
    nargs="*",
    default=[],
    help="labels of the Δ rings, in order (default: Δ, seed <s> and Δ, ind. <j>)",
)
parser.add_argument("--suffix", default="", help="appended to the output file names")
parser.add_argument(
    "--min_clade",
    type=int,
    default=1,
    help="draw only the branches into clades of at least this many leaves",
)
parser.add_argument("--branch_color", default="0.15")
parser.add_argument(
    "--cladogram", action="store_true", help="draw the topology only, tips aligned"
)
parser.add_argument(
    "--label_shift",
    type=float,
    default=0.0,
    help="move the ring labels down by this fraction of the tree radius",
)
parser.add_argument(
    "--cluster_ring_width",
    type=float,
    default=0.35,
    help="radial width of the cluster rings, as a fraction of a full ring",
)
parser.add_argument("--no_query", action="store_true", help="do not mark the query")
parser.add_argument(
    "--sqrt_depth",
    action="store_true",
    help="draw each node at the square root of its distance from the root",
)
parser.add_argument("--branch_lw", type=float, default=0.25)
parser.add_argument(
    "--no_clade_arc",
    action="store_true",
    help="do not draw the arc and label of the marked clade (still printed)",
)
parser.add_argument("--tree", default="./output/phylogeny/iqtree/tree.treefile")
parser.add_argument("--min_support", type=float, default=95)
parser.add_argument(
    "--taxdump",
    default="./output/taxonomy/taxdump",
    help="NCBI taxdump directory (nodes.dmp, names.dmp, merged.dmp) for the phylum ring;"
    " the ring is left out if it is missing",
)
parser.add_argument(
    "--phylum_ring", action="store_true", help="also draw a ring of phylum"
)
parser.add_argument("--n_phyla", type=int, default=5, help="phyla colored individually")
parser.add_argument(
    "--size", type=float, default=11, help="figure width and height (inches)"
)
parser.add_argument("--gap", type=float, default=22, help="gap at the top (degrees)")
parser.add_argument(
    "--font_scale", type=float, default=1.0, help="multiply every font size by this"
)
parser.add_argument(
    "--colorbars_top",
    action="store_true",
    help="place the color bars above the tree instead of below it",
)
parser.add_argument(
    "--legend_upper_left",
    action="store_true",
    help="place the cluster legend at the upper left instead of below the tree",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
assert len(args.seeds) == len(args.sides)
run = MIXTURE.dir_name(args)
sys.setrecursionlimit(100000)

with open("./script/conf.yaml") as f:
    refs = yaml.safe_load(f)["ref_structure"][args.name]
STATE = {"2QKE": "GS", "5JYT": "FS", "2LCL": "Active", "5OND": "Autoinhibited"}
state0 = STATE[refs["ref0"]["pdb_id"].upper()]
state1 = STATE[refs["ref1"]["pdb_id"].upper()]

## Δ of every sequence for every seed, rows in the order of names.tsv (s0 = query)
with open(f"./output/{run}/phylogeny/delta_by_seed.tsv") as f:
    header = f.readline().rstrip("\n").split("\t")
    rows = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
names = [r[0] for r in rows]
col = {h: i for i, h in enumerate(header)}
delta = {
    s: np.array([float(r[col[f"delta_seed{s}"]]) for r in rows]) for s in args.seeds
}
idx = {nm: i for i, nm in enumerate(names)}

## the rings of Δ, in order: (label, Δ, side), side 0 if the first-state side is the
## low-Δ end; the independent-site Δ is positive on the first-state side
models = []
for s, side in zip(args.seeds, args.sides):
    models.append((f"Δ, seed {s}", s, delta[s], side))
    for spec in args.ind:
        sol, after = map(int, spec.split(":"))
        if after != s:
            continue
        with open(f"./output/{run}/{args.ind_dir}/opt_{sol}/delta.tsv") as f:
            next(f)
            v = np.array([float(ln.split("\t")[1]) for ln in f if ln.strip()])
        models.append((f"Δ, ind. {sol}", f"ind_{sol}", -v, 0))

with open("./output/msa.pkl", "rb") as f:
    X = np.asarray(pickle.load(f)["msa"])
q = X[0]
identity = ((X == q) & (q != 0)).sum(1) / (q != 0).sum()

tree = Phylo.read(args.tree, "newick")
tree.root_at_midpoint()

## layout: leaves evenly around the circle in tree order; a node's radius is its
## distance from the root, its angle the middle of its children's
leaves = tree.get_terminals()
n_leaves = len(leaves)
angle, radius = {}, {}
for i, leaf in enumerate(leaves):
    angle[id(leaf)] = np.pi / 2 - np.radians(
        args.gap / 2 + (360 - args.gap) * (i + 0.5) / n_leaves
    )
depth = tree.depths()
if args.sqrt_depth:
    ## depths compressed by a square root: long tips shortened relative to the deep
    ## branches, the order and topology kept
    depth = {c: float(np.sqrt(v)) for c, v in depth.items()}
if args.cladogram:
    ## branch lengths ignored: a node's depth is the number of nodes above it, and every
    ## leaf at the depth of the deepest one, so that the tips line up
    nd = tree.depths(unit_branch_lengths=True)
    deepest = max(nd.values())
    depth = {c: (deepest if c.is_terminal() else nd[c]) for c in nd}
for c in tree.find_clades(order="postorder"):
    radius[id(c)] = depth[c]
    if not c.is_terminal():
        a = [angle[id(k)] for k in c.clades]
        angle[id(c)] = 0.5 * (min(a) + max(a))
r_max = max(radius.values())


def xy(r, a):
    return r * np.cos(a), r * np.sin(a)


## number of leaves under every node; with --min_clade, only the branches into clades of
## at least that many leaves are drawn (the tips and small clades are left out, the
## leaves keep their places in the rings)
n_under = {}
for c in tree.find_clades(order="postorder"):
    n_under[id(c)] = 1 if c.is_terminal() else sum(n_under[id(k)] for k in c.clades)
strong, weak = [], []
for c in tree.find_clades(order="preorder"):
    if c.is_terminal() or n_under[id(c)] < args.min_clade:
        continue
    kids = [k for k in c.clades if n_under[id(k)] >= args.min_clade]
    if not kids:
        continue
    a = sorted(angle[id(k)] for k in kids)
    r = radius[id(c)]
    if len(kids) > 1:
        strong.append(
            [
                xy(r, t)
                for t in np.linspace(a[0], a[-1], max(2, int((a[-1] - a[0]) * 60)))
            ]
        )
    for k in kids:
        seg = [xy(r, angle[id(k)]), xy(radius[id(k)], angle[id(k)])]
        supported = k.is_terminal() or (k.confidence or 0) >= args.min_support
        (strong if supported else weak).append(seg)

fig, ax = plt.subplots(figsize=(args.size, args.size))
ax.add_collection(LineCollection(weak, colors="0.75", linewidths=args.branch_lw))
ax.add_collection(
    LineCollection(strong, colors=args.branch_color, linewidths=args.branch_lw)
)

## rings
ring_w = 0.06 * r_max
gap = 0.012 * r_max
r0 = r_max * 1.03
d_theta = (360.0 - args.gap) / n_leaves
## other side (orange, as FS in Figure 3) -> white -> first-state side (blue, as GS)
cmap = LinearSegmentedColormap.from_list(
    "fold", ["#08306b", "tab:blue", "#f2f2f2", "tab:orange", "#7f3b08"][::-1]
)
cmap = cmap.reversed()
rings = []


def ring(values_by_leaf, color_fn, label, widen=1, width=1.0):
    """One ring of wedges, one per leaf, colored by color_fn(value); None = blank;
    width as a fraction of a full ring."""
    r_in = rings[-1][0] + rings[-1][2] + gap if rings else r0
    w = width * ring_w
    patches, colors = [], []
    for leaf in leaves:
        v = values_by_leaf[idx[leaf.name]]
        c = color_fn(v)
        if c is None:
            continue
        a = np.degrees(angle[id(leaf)])
        patches.append(
            Wedge(
                (0, 0),
                r_in + w,
                a - widen * d_theta / 2,
                a + widen * d_theta / 2,
                width=w,
            )
        )
        colors.append(c)
    ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors="none"))
    rings.append((r_in, label, w))


if args.ring_labels:
    assert len(args.ring_labels) == len(models)
    models = [(lab, *m[1:]) for lab, m in zip(args.ring_labels, models)]
changes = {}
for label, s, d, side in models:
    ## positive = the side of the component whose clusters give state0, drawn blue
    pref = -d if side == 0 else d
    lim = np.percentile(np.abs(pref), 95)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    ring(
        pref,
        lambda v, norm=norm, lim=lim: cmap(1 - norm(np.clip(v, -lim, lim))),
        label,
    )
    ## that component's cluster: the n sequences at its end of the ranking
    order = np.argsort(d[1:]) + 1
    if side == 1:
        order = order[::-1]
    member = np.zeros(len(names))
    member[order[: args.cluster_size]] = 1
    ring(
        member,
        lambda v: "black" if v else None,
        None,
        widen=3,
        width=args.cluster_ring_width,
    )

    ## Fitch changes of the split Δ < 0 over this tree
    sets, score = {}, 0
    for c in tree.find_clades(order="postorder"):
        if c.is_terminal():
            sets[id(c)] = {bool(d[idx[c.name]] < 0)}
        else:
            ch = [sets[id(k)] for k in c.clades]
            cnt = {v: sum(v in x for x in ch) for v in (False, True)}
            best = max(cnt.values())
            sets[id(c)] = {v for v, m in cnt.items() if m == best}
            score += len(ch) - best
    changes[s] = score

ring(identity, lambda v: plt.get_cmap("Greys")(0.1 + 0.85 * v), "identity to query")

## phylum of each sequence, from the TaxID of its UniRef header and the NCBI taxonomy
phylum_handles = []
if os.path.isdir(args.taxdump):
    import re
    from collections import Counter

    with open("./script/conf.yaml") as f:
        msa_file = yaml.safe_load(f)["msa_file"][args.name]
    taxid = {}
    with open(f"./data/{msa_file}") as f:
        for ln in f:
            if ln.startswith(">"):
                m = re.search(r"TaxID=(\d+)", ln)
                if m:
                    taxid.setdefault(ln[1:].split()[0], int(m.group(1)))
    with open("./output/phylogeny/names.tsv") as f:
        msa_id = dict(ln.rstrip("\n").split("\t") for ln in list(f)[1:])
    parent, rank = {}, {}
    with open(f"{args.taxdump}/nodes.dmp") as f:
        for ln in f:
            c = ln.split("\t|\t")
            parent[int(c[0])], rank[int(c[0])] = int(c[1]), c[2]
    with open(f"{args.taxdump}/merged.dmp") as f:
        merged = {
            int(ln.split("\t|\t")[0]): int(ln.split("\t|\t")[1].split("\t")[0])
            for ln in f
        }

    def phylum_of(t):
        t = merged.get(t, t)
        for _ in range(100):
            if t not in parent:
                return None
            if rank[t] == "phylum":
                return t
            if parent[t] == t:
                return None
            t = parent[t]
        return None

    ph = [phylum_of(taxid[msa_id[nm]]) if msa_id[nm] in taxid else None for nm in names]
    sci = {}
    want = {p for p in ph if p}
    with open(f"{args.taxdump}/names.dmp") as f:
        for ln in f:
            c = ln.split("\t|\t")
            if int(c[0]) in want and c[3].startswith("scientific name"):
                sci[int(c[0])] = c[1]
    top = [p for p, _ in Counter(p for p in ph if p).most_common(args.n_phyla)]
    ## muted colors (Paul Tol), clear of the blue, orange and green of the other panels
    palette = ["#882255", "#DDCC77", "#44AA99", "#CC6677", "#999933", "#AA4499"]
    color_of = {p: palette[i % len(palette)] for i, p in enumerate(top)}
    code = np.array([top.index(p) if p in top else (-1 if p else -2) for p in ph])
    if args.phylum_ring:
        ring(
            code,
            lambda v: (
                palette[int(v) % len(palette)]
                if v >= 0
                else ("0.7" if v == -1 else None)
            ),
            "phylum",
        )
        phylum_handles = [
            Patch(color=color_of[p], label=sci.get(p, str(p))) for p in top
        ]
        phylum_handles.append(Patch(color="0.7", label="other phyla"))

## the clade with the largest excess of first-state-side sequences, for the first seed
s_ref, side_ref = args.seeds[0], args.sides[0]
pos_side = (-delta[s_ref] if side_ref == 0 else delta[s_ref]) > 0
best, clade = None, None
for c in tree.get_nonterminals():
    k = np.array([idx[x.name] for x in c.get_terminals()])
    score = 2 * pos_side[k].sum() - len(k)
    if best is None or score > best:
        best, clade, members = score, c, k
a_cl = [angle[id(x)] for x in clade.get_terminals()]
r_arc = rings[-1][0] + rings[-1][2] + 2.5 * gap
t = np.linspace(min(a_cl) - np.radians(d_theta), max(a_cl) + np.radians(d_theta), 400)
if not args.no_clade_arc:
    ax.plot(*xy(r_arc, t), color="black", lw=2.5, solid_capstyle="butt")
n_side = int(pos_side[members].sum())
clade_phyla = ""
if os.path.isdir(args.taxdump):
    names_ph = sorted({sci.get(ph[i], "") for i in members if ph[i]} - {""})
    clade_phyla = f", {len(names_ph)} phyla"
    print(f"marked clade phyla: {', '.join(names_ph)}")
print(
    f"marked clade: {len(members)} sequences, {n_side} of the {int(pos_side.sum())}"
    f" {state0}-side sequences of seed {s_ref} ({n_side / pos_side.sum():.0%})"
)
a_mid = 0.5 * (min(a_cl) + max(a_cl))
if not args.no_clade_arc:
    ax.text(
        *xy(r_arc + 0.04 * r_max, a_mid),
        f"{state0}-side clade\n{len(members):,} sequences\n{clade_phyla.lstrip(', ')}",
        ha="left" if np.cos(a_mid) >= 0 else "right",
        va="center",
        fontsize=13,
    )

## the query
qa = angle[id(next(lf for lf in leaves if lf.name == names[0]))]
r_star = rings[-1][0] + rings[-1][2] + 2.5 * gap
if not args.no_query:
    ax.plot(*xy(r_star, qa), marker="*", ms=18, color="black")
    ax.text(
        *xy(r_star + 0.05 * r_max, qa),
        "query",
        ha="right" if np.cos(qa) < 0 else "left",
        va="center",
        fontsize=13,
    )

## ring labels in the gap at the top, the thin cluster rings unlabeled
for r_in, label, w in rings:
    if label:
        ax.text(
            0,
            r_in + w / 2 - args.label_shift * r_max,
            label,
            ha="center",
            va="center",
            fontsize=11 * args.font_scale,
            zorder=6,
        )

lim_xy = rings[-1][0] + ring_w + 0.25 * r_max
ax.set_xlim(-lim_xy, lim_xy)
ax.set_ylim(-lim_xy, lim_xy)
ax.set_aspect("equal")
ax.axis("off")

## color bars for the Δ rings and the identity ring, and a legend for the cluster rings
## and the query, below the tree. Each Δ ring is scaled to the 95th percentile of its
## |Δ|, so the Δ bar is labelled by side, not by value
fs = 13 * args.font_scale
y_cb = 1.03 if args.colorbars_top else -0.01
cax = ax.inset_axes([0.04, y_cb, 0.4, 0.03])
cb = fig.colorbar(
    plt.cm.ScalarMappable(cmap=cmap.reversed(), norm=plt.Normalize(-1, 1)),
    cax=cax,
    orientation="horizontal",
)
cb.set_ticks([-1, 0, 1], labels=[f"{state1} side", "0", f"{state0} side"])
cb.ax.tick_params(labelsize=fs - 1)
cb.set_label("Δ(x)", fontsize=fs)
cax2 = ax.inset_axes([0.56, y_cb, 0.4, 0.03])
cb2 = fig.colorbar(
    plt.cm.ScalarMappable(
        cmap=LinearSegmentedColormap.from_list(
            "identity", [plt.get_cmap("Greys")(0.1 + 0.85 * v) for v in (0, 1)]
        ),
        norm=plt.Normalize(0, 1),
    ),
    cax=cax2,
    orientation="horizontal",
)
cb2.set_ticks([0, 0.5, 1])
cb2.ax.tick_params(labelsize=fs - 1)
cb2.set_label("Identity to query", fontsize=fs)
if args.colorbars_top:
    ## labels above the bars, tick labels below them
    for c in (cb, cb2):
        c.ax.xaxis.set_label_position("top")
handles = [
    Patch(color="black", label=f"{state0}-side cluster, n = {args.cluster_size}"),
]
if not args.no_query:
    handles.append(
        plt.Line2D([], [], ls="", marker="*", ms=14, color="black", label="query")
    )
ax.legend(
    handles=handles,
    loc="upper left" if args.legend_upper_left else "upper center",
    bbox_to_anchor=(0.0, 1.0) if args.legend_upper_left else (0.5, -0.11),
    ncol=1 if args.legend_upper_left else 2,
    fontsize=fs,
    frameon=False,
)
if phylum_handles:
    ax.add_artist(ax.get_legend())
    ax.legend(
        handles=phylum_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=3,
        fontsize=13,
        frameon=False,
        title="phylum",
        title_fontsize=13,
    )
out = f"./output/{run}/phylogeny/tree_delta{args.suffix}"
for ext in ("png", "pdf", "eps"):
    fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
print(f"Saved {out}.{{png,pdf,eps}}; Fitch changes of the side of Δ: {changes}")
