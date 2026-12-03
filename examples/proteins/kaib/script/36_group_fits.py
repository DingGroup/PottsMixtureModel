"""Group the ten Potts mixture fits by the Spearman correlation of their component
preferences (Supplementary Tables 2 and 4; Methods, "Grouping and labelling the ten fits").

The component preference Δ(x) of every sequence under every seed is read from
output/<run>/phylogeny/delta_by_seed.tsv (12_tree_stats.py), whose first row is the
query. Over all other sequences, the absolute Spearman correlation |ρ| between the Δ of
every pair of seeds gives the distance 1 - |ρ|, and the fits are grouped by
average-linkage clustering of that distance cut at 1 - --cutoff, so that fits in the
same group rank the sequences with an average |ρ| of at least --cutoff.

The components of every fit are then labelled: with --align_to, so that its Δ
correlates positively with that of one seed (KaiB, seed 3); with --flips, from a table of
seed and flip columns (RfaH, 37_orient_by_family.py). The signed correlation matrix is
printed with the seeds in group order, as in the tables, and written to
output/<run>/fit_groups.tsv.
"""

import argparse

import numpy as np
import pandas as pd
from run_options import MIXTURE
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
parser.add_argument("--cutoff", type=float, default=0.8, help="minimum average |rho|")
label = parser.add_mutually_exclusive_group()
label.add_argument("--align_to", type=int, help="label so that rho with this seed > 0")
label.add_argument("--flips", help="table of seed and flip columns")
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

delta = pd.read_csv(f"./output/{run}/phylogeny/delta_by_seed.tsv", sep="\t")
X = np.array([delta[f"delta_seed{s}"].to_numpy()[1:] for s in args.seeds])  ## no query
print(f"{X.shape[1]} sequences other than the query")
rho = spearmanr(X, axis=1).statistic
rho = np.atleast_2d(rho)

## groups: average linkage of 1 - |rho|
dist = 1 - np.abs(rho)
np.fill_diagonal(dist, 0)
Z = linkage(squareform(dist, checks=False), method="average")
cluster = fcluster(Z, t=1 - args.cutoff, criterion="distance")

## labels of the components
if args.flips:
    t = pd.read_csv(args.flips, sep="\t")
    flip = dict(zip(t["seed"].astype(int), t["flip"].astype(int)))
elif args.align_to is not None:
    ref = args.seeds.index(args.align_to)
    flip = {s: int(rho[i, ref] < 0) for i, s in enumerate(args.seeds)}
else:
    flip = {s: 0 for s in args.seeds}
sign = np.array([-1 if flip.get(s, 0) else 1 for s in args.seeds])
signed = rho * np.outer(sign, sign)

## seeds in group order: groups by their first seed in --seeds, then within a group as
## in --seeds
order = []
for c in dict.fromkeys(cluster):
    order += [i for i in range(len(args.seeds)) if cluster[i] == c]
names = [args.seeds[i] for i in order]
groups = [[args.seeds[i] for i in order if cluster[i] == c] for c in dict.fromkeys(cluster)]
print("groups:", "; ".join(" ".join(map(str, g)) for g in groups))
print("flips:", {s: flip.get(s, 0) for s in args.seeds})

table = pd.DataFrame(signed[np.ix_(order, order)], index=names, columns=names)
print(table.round(2).to_string())
table.round(4).to_csv(f"./output/{run}/fit_groups.tsv", sep="\t")
print(f"Wrote ./output/{run}/fit_groups.tsv")
