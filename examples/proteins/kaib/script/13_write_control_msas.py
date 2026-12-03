"""Sub-MSAs of control sequence sets, to fold with AF2 next to the Δ clusters.

The AF2 counterpart of the MSA Transformer controls of step 11. For one seed and one
end of its Δ ranking (--side 0 or 1, the cluster whose AF2 predictions are tested),
writes, in the format of step 06 (the query, then the sequences, with their A3M
insertions, from the MSA in ./data):

  ident_top_<n>.a3m             the n sequences most identical to the query, for the
                                sizes of step 06
  matched<side>_<n>_r<r>.a3m    n sequences from outside the Δ cluster of size n with
                                the same distribution of identity to the query
                                (bins of 0.02), --draws draws per size of --sizes
  clade50_<side>_<n>_r<r>.a3m   every sequence of the Δ cluster replaced by a random
                                sequence of its own clade from outside the cluster,
                                with clades cut at 50% identity as in
                                11_msat_clade_controls.py; same sizes and draws
  covmatched<side>_<n>_r<r>.a3m n sequences from outside the Δ cluster with the same
                                gap pattern as its members over --cov_window (85-95
                                by default) and the closest identity to the query
                                available; same sizes and draws
  random_<n>_r<r>.a3m           n sequences drawn at random from the whole MSA,
                                --random_draws draws at each of --random_sizes

into output/<run>/seed_<seed>/fold/controls/msa/, which
`sbatch --array=0-<N-1> script/07_colabfold.sh <run>/seed_<seed> controls` folds.
The Δ cluster of size n is the n sequences at that end of the ranking of
06_rank_sequences.py, as in step 06. Identity to the query is the fraction of the
query's non-gap positions with the same residue in the filtered MSA
(output/msa.pkl). Also writes controls.tsv there, merged with the records of earlier
runs: per file, the arm, n, draw, mean
identity to the query, and the fallbacks: for a clade-matched set, how many
sequences had to come from outside their clade; for a coverage-matched set, how
many had no exact gap-pattern match outside the cluster.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import pickle

import numpy as np
import yaml
from run_options import MIXTURE
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from pottsmix.msa import read_a3m

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--side", type=int, required=True, choices=[0, 1])
parser.add_argument("--sizes", type=int, nargs="*", default=[50, 100, 250, 500, 1000])
parser.add_argument("--draws", type=int, default=10)
parser.add_argument(
    "--random_sizes",
    type=int,
    nargs="*",
    default=[],
    help="also write random sets of these sizes (random_<n>_r<r>.a3m)",
)
parser.add_argument("--random_draws", type=int, default=30)
parser.add_argument(
    "--first_draw",
    type=int,
    default=0,
    help="number the draws from this one (r<first_draw>, ...), drawn from random streams"
    " of their own, so that more draws can be added without changing the earlier ones",
)
parser.add_argument(
    "--set",
    default="controls",
    help="write to fold/<set>/msa and <set>.tsv (e.g. controls_extra for added draws,"
    " folded as its own set)",
)
parser.add_argument(
    "--clade62",
    action="store_true",
    help="also write sets matched by 62%%-identity clade (clade62_*)",
)
parser.add_argument(
    "--cov_window",
    type=int,
    nargs=2,
    default=[85, 95],
    help="positions (1-based, inclusive) whose gap pattern coverage-matched sets keep",
)
parser.add_argument(
    "--skip_coverage", action="store_true", help="do not write coverage-matched sets"
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

with open("./script/conf.yaml") as f:
    config = yaml.safe_load(f)
raw = read_a3m(f"./data/{config['msa_file'][args.name]}")
with open("./output/msa.pkl", "rb") as f:
    md = pickle.load(f)
X = np.asarray(md["msa"])
ids = list(md["ids"])
assert ids[0] == "query"

## the filtered MSA without the query, and identity of each sequence to the query
q = X[0]
nongap = q != 0
ident = (((X == q) & nongap).sum(1) / nongap.sum())[1:]
X1, ids1 = X[1:], ids[1:]
N = len(ids1)
pos = {k: i for i, k in enumerate(ids1)}

## the Δ ranking of step 06, most component-0-like first, query left out
with open(f"./output/{run}/seed_{args.seed}/logprobratio.pkl", "rb") as f:
    ranked = [k for k in pickle.load(f)["ids"] if k != "query"]
order = np.array([pos[k] for k in ranked])
if args.side == 1:
    order = order[::-1]

clades = fcluster(linkage(pdist(X1, "hamming"), "average"), 1 - 0.50, "distance")
bins = np.floor(ident / 0.02).astype(int)
## the streams of draws numbered from --first_draw; with 0, those of the original run
base = args.seed + 10007 * args.first_draw
rng = np.random.default_rng(base)
## a separate stream, so that adding this arm leaves the other draws unchanged
rng_cov = np.random.default_rng(base + 1000)
## and another for the random sets
rng_rand = np.random.default_rng(base + 2000)
## the 62%-identity clades, with a stream of their own
clades62 = fcluster(linkage(pdist(X1, "hamming"), "average"), 1 - 0.62, "distance")
rng_c62 = np.random.default_rng(base + 3000)
cov_gap = X1[:, args.cov_window[0] - 1 : args.cov_window[1]] == 0


def matched(cluster_idx):
    """Same identity-to-query distribution as the cluster, drawn from outside it."""
    outside = np.setdiff1d(np.arange(N), cluster_idx)
    picked = []
    for b in bins[cluster_idx]:
        pool = np.setdiff1d(outside[bins[outside] == b], picked)
        w = 1
        while len(pool) == 0:
            pool = np.setdiff1d(outside[np.abs(bins[outside] - b) <= w], picked)
            w += 1
        picked.append(rng.choice(pool))
    return np.array(picked)


def clade_matched(cluster_idx, labels=None, gen=None):
    """Each member replaced by a random member of its own clade outside the cluster;
    from anywhere outside the cluster if the whole clade is inside it."""
    labels = clades if labels is None else labels
    gen = rng if gen is None else gen
    inside = np.zeros(N, bool)
    inside[cluster_idx] = True
    used = np.zeros(N, bool)
    picked, n_any = [], 0
    for i in cluster_idx:
        pool = np.flatnonzero((labels == labels[i]) & ~inside & ~used)
        if len(pool) == 0:
            pool = np.flatnonzero(~inside & ~used)
            n_any += 1
        choice = gen.choice(pool)
        used[choice] = True
        picked.append(choice)
    return np.array(picked), n_any


def coverage_matched(cluster_idx, rng):
    """Same gap pattern as each member over the --cov_window positions, drawn from
    outside the cluster, with the closest identity to the query available; returns
    the indices and how many members had no exact gap-pattern match outside the
    cluster (then the closest pattern, by Hamming distance, is used)."""
    outside = np.setdiff1d(np.arange(N), cluster_idx)
    used = np.zeros(N, bool)
    picked, n_inexact = [], 0
    for i in cluster_idx:
        free = outside[~used[outside]]
        dist = (cov_gap[free] != cov_gap[i]).sum(1)
        best = free[dist == dist.min()]
        n_inexact += dist.min() > 0
        ## among those, the closest identity bin, at random within it
        bd = np.abs(bins[best] - bins[i])
        choice = rng.choice(best[bd == bd.min()])
        used[choice] = True
        picked.append(choice)
    return np.array(picked), n_inexact


out = f"./output/{run}/seed_{args.seed}/fold/{args.set}/msa"
os.makedirs(out, exist_ok=True)
table = []


def write(stem, idx, arm, n, r, n_any=0):
    with open(f"{out}/{stem}.a3m", "w") as f:
        f.write(">query\n" + raw["query"] + "\n")
        f.writelines(f">{ids1[i]}\n{raw[ids1[i]]}\n" for i in idx)
    table.append((stem, arm, n, r, f"{ident[idx].mean():.3f}", n_any))


max_n = {"kaib": 2000, "rfah": 1000}[args.name]
ident_order = np.argsort(-ident, kind="stable")
if args.first_draw == 0:
    for n in range(25, max_n + 1, 25):
        write(f"ident_top_{n}", ident_order[:n], "ident_top", n, 0)
for n in args.sizes:
    cluster = order[:n]
    for r in range(args.first_draw, args.first_draw + args.draws):
        write(
            f"matched{args.side}_{n}_r{r}",
            matched(cluster),
            f"matched{args.side}",
            n,
            r,
        )
        idx, n_any = clade_matched(cluster)
        write(f"clade50_{args.side}_{n}_r{r}", idx, f"clade50_{args.side}", n, r, n_any)
        if args.clade62:
            idx, n_any = clade_matched(cluster, clades62, rng_c62)
            write(
                f"clade62_{args.side}_{n}_r{r}",
                idx,
                f"clade62_{args.side}",
                n,
                r,
                n_any,
            )
        if args.skip_coverage:
            continue
        idx, n_inexact = coverage_matched(cluster, rng_cov)
        write(
            f"covmatched{args.side}_{n}_r{r}",
            idx,
            f"covmatched{args.side}",
            n,
            r,
            n_inexact,
        )
    print(f"n={n}: Δ cluster mean identity {ident[cluster].mean():.3f}", flush=True)

for n in args.random_sizes:
    for r in range(args.first_draw, args.first_draw + args.random_draws):
        write(f"random_{n}_r{r}", rng_rand.choice(N, n, replace=False), "random", n, r)

## merge with the records of earlier runs (e.g. for the other side), by file
tsv = f"{out}/../{args.set}.tsv"
records = {}
if os.path.exists(tsv):
    with open(tsv) as f:
        next(f)
        for ln in f:
            if ln.strip():
                records[ln.split("\t")[0]] = ln.rstrip("\n")
for row in table:
    records[row[0]] = "\t".join(map(str, row))
with open(tsv, "w") as f:
    f.write("file\tarm\tn\tdraw\tmean_identity\tfallbacks\n")
    f.writelines(records[k] + "\n" for k in sorted(records))
print(f"Wrote {len(table)} sub-MSAs to {out}")
