"""Numbers of the KaiB tree analysis (Results, "Controls for the KaiB clusters", Fig. 4e).

Compares the ground-state (GS) side of the Potts mixture (seed --seed, Δ < 0, the end of
its cluster 0) with that of the independent-site (IS) mixture (solution --ind, Δ > 0 in
output/<run>/independent_site_train/opt_<ind>/delta.tsv, 22_independent_site_mixture.py)
over the tree of 12_iqtree.sh (midpoint-rooted). The large clade is the largest clade
of which at least --min_fraction of the sequences are on the GS side under the Potts
mixture. Prints:

  - the sequences that both models place on the GS side, and how many are in the clade;
  - the Spearman correlation of the two preferences over those in the clade, both
    oriented so that larger is further toward the GS side;
  - the overlap of the n - 1 sequences closest to the GS end under each model, the query
    excluded (clusters of size n = 32 and 128);
  - the sequences on the GS side under the Potts mixture only, and how many lie outside
    the clade; and how many of each model's cluster of size 128 come from the clade;
  - the sequences at least 70% identical to the query and the side each model puts them.
"""

import argparse
import pickle

import numpy as np
import pandas as pd
from Bio import Phylo
from run_options import MIXTURE
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--ind", type=int, default=1, help="IS mixture solution")
parser.add_argument("--tree", default="./output/phylogeny/iqtree/tree.treefile")
parser.add_argument("--ns", type=int, nargs="*", default=[32, 128])
parser.add_argument(
    "--min_fraction",
    type=float,
    default=0.9,
    help="the large clade is the largest with at least this fraction on the GS side",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

delta = pd.read_csv(f"./output/{run}/phylogeny/delta_by_seed.tsv", sep="\t")
names = delta.tree_name.to_list()
potts = -delta[f"delta_seed{args.seed}"].to_numpy()  ## larger: further toward GS
ind = pd.read_csv(f"./output/{run}/independent_site_train/opt_{args.ind}/delta.tsv", sep="\t")
assert ind.tree_name.to_list() == names
indep = ind.delta_ind.to_numpy()  ## larger: further toward GS
gs_p, gs_i = potts > 0, indep > 0
is_query = np.arange(len(names)) == 0

with open("./output/msa.pkl", "rb") as f:
    X = np.asarray(pickle.load(f)["msa"])
q = X[0]
identity = ((X == q) & (q != 0)).sum(1) / (q != 0).sum()

## the largest clade with at least --min_fraction of its sequences on the GS side
tree = Phylo.read(args.tree, "newick")
tree.root_at_midpoint()
idx = {nm: i for i, nm in enumerate(names)}
best = []
for c in tree.find_clades():
    leaves = [idx[t.name] for t in c.get_terminals()]
    if gs_p[leaves].mean() >= args.min_fraction and len(leaves) > len(best):
        best = leaves
in_clade = np.zeros(len(names), bool)
in_clade[best] = True
print(f"large clade: {in_clade.sum()} sequences")

both = gs_p & gs_i
print(f"GS side under both models: {both.sum()}, of which {(both & in_clade).sum()} in the clade")
sel = both & in_clade
rho = spearmanr(potts[sel], indep[sel]).statistic
print(f"Spearman rho of the two preferences over these {sel.sum()} sequences: {rho:.2f}")

for n in args.ns:
    order_p = [i for i in np.argsort(-potts) if not is_query[i]][: n - 1]
    order_i = [i for i in np.argsort(-indep) if not is_query[i]][: n - 1]
    shared = len(set(order_p) & set(order_i))
    print(
        f"n = {n}: {shared} of the {n - 1} sequences closest to the GS end shared;"
        f" from the clade: Potts {in_clade[order_p].sum()}, IS {in_clade[order_i].sum()}"
    )

only_p = gs_p & ~gs_i & ~is_query
print(
    f"GS side under the Potts mixture only: {only_p.sum()},"
    f" of which {(only_p & ~in_clade).sum()} outside the clade"
)

near = (identity >= 0.7) & ~is_query
print(
    f"sequences >= 70% identical to the query: {near.sum()};"
    f" on the GS side: Potts {(near & gs_p).sum()}, IS {(near & gs_i).sum()}"
)
