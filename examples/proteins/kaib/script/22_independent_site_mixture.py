"""Two-component independent-site mixture of the MSA, fitted by EM, against the Potts fits.

The control for the Potts mixture without couplings: p(x) = Σ_k π_k Π_i f_k,i(x_i),
with 21 states per site (gap included), fitted to the training sequences of the filtered
MSA (msa_train of output/msa.pkl, as 02_train_pottsmix.py; with --split all, every
natural sequence, the query left out) weighted uniformly, as in 02_train_pottsmix.py,
and scored on the validation sequences (msa_val), by which the solutions are ranked, as
04_evaluate_pottsmix.py ranks the Potts fits. EM from
--n_starts random initial responsibilities, each to a relative change of the
log-likelihood below --tol, with a pseudocount --pseudocount per state in the M-step.
The component preference of a sequence is Δ_ind = log π_0 p_0(x) - log π_1 p_1(x), oriented
so that positive is the side of cluster 0 of seed --align_to (as in
20_plot_delta_seed_pair.py).

Prints, per start, the log-likelihood per sequence, the mixture weight and the Spearman
correlation of Δ_ind with the Δ of seed --align_to; and for the best start, against
every Potts seed (each aligned to --align_to): the Spearman correlation over all
sequences and below and at or above --ident_cut identity to the query, the fraction on
the same side of Δ = 0 as seed --align_to, the separation of the marked clade of
12_plot_tree.py (difference of means over the standard deviation) and on which side
the near-query sequences fall.

Writes output/<run>/independent_site_train/ (with --split all, independent_site/):
{starts.tsv, delta_ind.tsv, delta_ind_vs_seed<s>.png},
and, for each of the --n_save best distinct solutions (starts grouped when their Δ_ind agree with
Spearman >= --same_rho),
the parameters (log f, log π; component 0 the side positive in Δ_ind) and Δ_ind of its
best start to opt_<j>/{params.pkl, delta.tsv}.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
from Bio import Phylo
from run_options import MIXTURE
from scipy.special import logsumexp
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument("--n_starts", type=int, default=50)
parser.add_argument("--split", choices=["train", "all"], default="train")
parser.add_argument("--max_iter", type=int, default=2000)
parser.add_argument("--tol", type=float, default=1e-9)
parser.add_argument("--pseudocount", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--align_to", type=int, default=3)
parser.add_argument("--ident_cut", type=float, default=0.7)
parser.add_argument("--same_rho", type=float, default=0.98)
parser.add_argument(
    "--n_save", type=int, default=2, help="distinct optima whose parameters are saved"
)
parser.add_argument("--plot_seeds", type=int, nargs="*", default=[3, 9])
parser.add_argument("--tree", default="./output/phylogeny/iqtree/tree.treefile")
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)
sys.setrecursionlimit(100000)
Q = 21

with open("./output/msa.pkl", "rb") as f:
    md = pickle.load(f)
X = np.asarray(md["msa"])
N, L = X.shape
q = X[0]
identity = ((X == q) & (q != 0)).sum(1) / (q != 0).sum()


def one_hot(A):
    oh = np.zeros((len(A), L, Q))
    oh[np.arange(len(A))[:, None], np.arange(L), A] = 1
    return oh


## the sequences EM fits, and the held-out ones it is scored on
Xfit = np.asarray(md["msa_train"]) if args.split == "train" else X[1:]
onehot = one_hot(Xfit)
oh_val = one_hot(np.asarray(md["msa_val"]))
oh_all = one_hot(X)


def log_components(oh, logf, logpi):
    """log π_k p_k(x) of every sequence, (n, 2)."""
    return np.einsum("nlq,klq->nk", oh, logf) + logpi


def em(rng):
    r = rng.dirichlet([1, 1], size=len(onehot))
    prev = -np.inf
    for it in range(args.max_iter):
        ## M-step
        nk = r.sum(0)
        counts = np.einsum("nk,nlq->klq", r, onehot) + args.pseudocount
        logf = np.log(counts / counts.sum(2, keepdims=True))
        logpi = np.log(nk / nk.sum())
        ## E-step
        lc = log_components(onehot, logf, logpi)
        ll = logsumexp(lc, axis=1)
        r = np.exp(lc - ll[:, None])
        cur = ll.mean()
        if abs(cur - prev) < args.tol * abs(cur):
            break
        prev = cur
    return cur, logf, logpi, it + 1


## Potts Δ of every seed, each oriented with cluster 0 of seed --align_to positive
with open(f"./output/{run}/phylogeny/delta_by_seed.tsv") as f:
    header = f.readline().rstrip("\n").split("\t")
    rows = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
names = [r[0] for r in rows]
col = {h: i for i, h in enumerate(header)}
seeds = [int(h.replace("delta_seed", "")) for h in header[1:]]
raw = {s: np.array([float(r[col[f"delta_seed{s}"]]) for r in rows]) for s in seeds}
ref = -raw[args.align_to]
potts = {s: raw[s] * np.sign(spearmanr(raw[s][1:], ref[1:])[0]) for s in seeds}

## the marked clade of 12_plot_tree.py
tree = Phylo.read(args.tree, "newick")
tree.root_at_midpoint()
idx = {nm: i for i, nm in enumerate(names)}
pos_ref = ref > 0
best, marked = None, None
for c in tree.get_nonterminals():
    k = np.array([idx[x.name] for x in c.get_terminals()])
    score = 2 * pos_ref[k].sum() - len(k)
    if best is None or score > best:
        best, marked = score, k
in_clade = np.zeros(N, bool)
in_clade[marked] = True
rest = np.arange(N) > 0
near = rest & (identity >= args.ident_cut)
far = rest & (identity < args.ident_cut)

out = f"./output/{run}/independent_site" + ("_train" if args.split == "train" else "")
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(args.seed)
starts = []
for t in range(args.n_starts):
    ll, logf, logpi, n_it = em(rng)
    ll_val = logsumexp(log_components(oh_val, logf, logpi), axis=1).mean()
    lc = log_components(oh_all, logf, logpi)
    d = lc[:, 0] - lc[:, 1]
    rho = spearmanr(d[1:], ref[1:])[0]
    if rho < 0:  ## label the components so that Δ_ind agrees in sign with the reference
        d, logpi, logf = -d, logpi[::-1], logf[::-1]
        rho = -rho
    starts.append((ll, np.exp(logpi[0]), rho, n_it, d, logf, logpi, ll_val))
    print(
        f"start {t:2d}: ll/seq {ll:.4f} (validation {ll_val:.4f}), π_0 {np.exp(logpi[0]):.3f},"
        f" ρ with seed {args.align_to} {rho:.2f}, {n_it} iterations",
        flush=True,
    )
with open(f"{out}/starts.tsv", "w") as f:
    f.write("start\tll_per_seq\tll_val_per_seq\tpi0\tspearman_ref\titerations\n")
    for t, (ll, p0, rho, n_it, *_, ll_val) in enumerate(starts):
        f.write(f"{t}\t{ll:.6f}\t{ll_val:.6f}\t{p0:.4f}\t{rho:.4f}\t{n_it}\n")

## ranked by validation log-likelihood
order = np.argsort([-s[7] for s in starts])
lls = np.array([s[7] for s in starts])
print(
    f"\nbest validation ll/seq {lls.max():.4f}; starts within 1e-4 of it:"
    f" {(lls > lls.max() - 1e-4).sum()} of {len(starts)}"
)
## distinct solutions: in order of validation log-likelihood, a start joins the first kept
## solution whose Δ_ind it matches (Spearman >= --same_rho), else starts a new one
groups = []
for t in order:
    for g in groups:
        if spearmanr(starts[t][4][rest], starts[g[0]][4][rest])[0] >= args.same_rho:
            g.append(t)
            break
    else:
        groups.append([t])
for j, g in enumerate(groups):
    ll, p0, rho, n_it, dv, logf, logpi, ll_val = starts[g[0]]
    rhos = ", ".join(
        f"seed {p} {spearmanr(dv[rest], potts[p][rest])[0]:.2f}"
        for p in args.plot_seeds
    )
    print(
        f"  solution {j}: ll/seq {ll:.3f} (validation {ll_val:.3f}), {len(g)} starts, π_0 {p0:.2f}; ρ with {rhos};"
        f" marked clade on + side {np.mean(dv[in_clade] > 0):.0%},"
        f" near-query on + side {np.mean(dv[near] > 0):.0%}"
    )
    if j >= args.n_save:
        continue
    ## the best start of each of the --n_save best solutions: parameters and Δ_ind
    od = f"{out}/opt_{j}"
    os.makedirs(od, exist_ok=True)
    with open(f"{od}/params.pkl", "wb") as f:
        pickle.dump(
            {
                "logf": logf,
                "logpi": logpi,
                "ll_per_seq": ll,
                "ll_val_per_seq": ll_val,
                "start": int(g[0]),
            },
            f,
        )
    with open(f"{od}/delta.tsv", "w") as f:
        f.write("tree_name\tdelta_ind\n")
        f.writelines(f"{nm}\t{dv[i]:.4f}\n" for i, nm in enumerate(names))
    print(f"    saved to {od}")
d = starts[order[0]][4]
sd = d[rest].std()
with open(f"{out}/delta_ind.tsv", "w") as f:
    f.write("tree_name\tdelta_ind\n")
    f.writelines(f"{nm}\t{d[i]:.4f}\n" for i, nm in enumerate(names))

print(
    f"\nbest start against the Potts seeds (each aligned to seed {args.align_to}); "
    f"marked clade: {in_clade.sum()} sequences, near-query: {near.sum()}"
)
print(
    "seed   ρ all  ρ id<cut  ρ id>=cut  same side as ref  "
    "clade sep (ind | Potts)  near-query on + side (ind | Potts)"
)


def sep(v):
    return (v[in_clade & rest].mean() - v[~in_clade & rest].mean()) / v[rest].std()


for s in seeds:
    p = potts[s]
    print(
        f"{s:>4}  {spearmanr(d[rest], p[rest])[0]:6.2f}  {spearmanr(d[far], p[far])[0]:8.2f}"
        f"  {spearmanr(d[near], p[near])[0]:9.2f}  {np.mean((d[rest] > 0) == (p[rest] > 0)):16.0%}"
        f"  {sep(d):10.2f} | {sep(p):5.2f}  {np.mean(d[near] > 0):17.0%} | {np.mean(p[near] > 0):.0%}"
    )
print(
    f"independent-site Δ on the same side as seed {args.align_to}: "
    f"{np.mean((d[rest] > 0) == (ref[rest] > 0)):.0%}; marked clade on + side:"
    f" {np.mean(d[in_clade] > 0):.0%} (seed {args.align_to}: {np.mean(ref[in_clade] > 0):.0%})"
)

for s in args.plot_seeds:
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    o = np.argsort(identity[rest])
    sc = ax.scatter(
        potts[s][rest][o],
        d[rest][o],
        c=identity[rest][o],
        cmap="Purples",
        vmin=0.1,
        vmax=0.9,
        s=8,
        lw=0,
    )
    ax.plot(potts[s][0], d[0], "*", ms=18, color="gold", mec="black", mew=0.8)
    ax.axhline(0, color="0.5", lw=0.8, ls="--")
    ax.axvline(0, color="0.5", lw=0.8, ls="--")
    ax.set_xlabel(f"Potts mixture Δ, seed {s}", fontsize=16)
    ax.set_ylabel("Independent-site mixture Δ", fontsize=16)
    fig.colorbar(sc, ax=ax, label="Identity to query")
    fig.tight_layout()
    fig.savefig(f"{out}/delta_ind_vs_seed{s}.png", dpi=200)
print(f"Saved {out}/{{starts.tsv,delta_ind.tsv,delta_ind_vs_seed*.png}}")
