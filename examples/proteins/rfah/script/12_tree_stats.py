"""How the Δ split of every seed sits on the tree of 12_build_tree.py.

A split of the MSA that follows lineages changes side in few places on the tree; one
that arises independently in many lineages changes side in many. For every seed this
counts, by Fitch parsimony over output/phylogeny/tree.nwk:

  changes       minimum number of changes of the trait "Δ < 0" over the tree; a split
                along one lineage needs 1
  shuffled      the same count with the labels shuffled over the same leaves (mean of
                50), for scale
  clades / fitch, for the clusters of n = 32 and 128 at either end of the Δ ranking:
                the number of maximal clades all of whose leaves are in the cluster
                (how many separate pieces of the tree the cluster is made of), and the
                Fitch changes of cluster membership; random sets of n sequences give
                about n of each

With --confident p, a sequence counts toward "changes" only if its larger posterior
exceeds p (|Δ| > log(p / (1 - p))); the others are treated as missing, which for
parsimony is the same as pruning them from the tree. Several values may be given.

--tree takes another tree with the same leaf names, such as the IQ-TREE tree of
12_iqtree.sh (output/phylogeny/iqtree/tree.treefile). --bootstrap takes a file of
trees, one Newick tree per line, such as its bootstrap trees (tree.ufboot), and then
also prints, per seed, the changes of the split over --n_boot of them (mean, min and
max), to show how much the count depends on the topology.

Writes output/<run>/phylogeny/delta_by_seed.tsv, Δ = G_0 - G_1 of every sequence of the
MSA (tree names of names.tsv) for every seed, and prints the counts.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import io
import pickle
import sys

import jax.tree_util as jtu
import numpy as np
import yaml
from Bio import Phylo
from run_options import MIXTURE

from pottsmix.potts import compute_energy

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
parser.add_argument("--confident", type=float, nargs="*", default=[0.9, 0.99, 0.9999])
parser.add_argument("--tree", default="./output/phylogeny/tree.nwk")
parser.add_argument("--bootstrap", help="file of Newick trees, one per line")
parser.add_argument("--n_boot", type=int, default=100)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

sys.setrecursionlimit(100000)
with open("./output/phylogeny/names.tsv") as f:
    names = [ln.split("\t")[0] for ln in f.read().split("\n")[1:] if ln]
leaf_index = {nm: i for i, nm in enumerate(names)}


class Tree:
    """A tree in post-order, with the leaf indices under every node."""

    def __init__(self, tree):
        self.root = tree.root
        self.nodes = list(tree.find_clades(order="postorder"))
        self.leaves_of = {}
        for c in self.nodes:
            if c.is_terminal():
                self.leaves_of[id(c)] = np.array([leaf_index[c.name]])
            else:
                self.leaves_of[id(c)] = np.concatenate(
                    [self.leaves_of[id(k)] for k in c.clades]
                )

    def fitch(self, state):
        """Fitch parsimony score of a binary trait; state is 0, 1, or -1 for missing.

        Multifurcations are scored by counting the children that lack the most
        common state."""
        sets, score = {}, 0
        for c in self.nodes:
            if c.is_terminal():
                s = state[leaf_index[c.name]]
                sets[id(c)] = {0, 1} if s < 0 else {int(s)}
            else:
                ch = [sets[id(k)] for k in c.clades]
                cnt = {s: sum(s in x for x in ch) for s in (0, 1)}
                best = max(cnt.values())
                sets[id(c)] = {s for s, v in cnt.items() if v == best}
                score += len(ch) - best
        return score

    def n_clades(self, member):
        """Number of maximal clades whose leaves are all members."""
        pure = {id(c): bool(member[self.leaves_of[id(c)]].all()) for c in self.nodes}
        if pure[id(self.root)]:
            return 1
        return sum(pure[id(k)] for c in self.nodes if not pure[id(c)] for k in c.clades)


tree = Tree(Phylo.read(args.tree, "newick"))
print(f"tree: {args.tree}")
fitch, n_clades = tree.fitch, tree.n_clades


with open("./output/msa.pkl", "rb") as f:
    X = np.asarray(pickle.load(f)["msa"])
N = len(X)
assert N == len(names)

deltas = {}
for s in args.seeds:
    with open(f"./output/{run}/seed_{s}/best_step.yaml") as f:
        st = yaml.safe_load(f)["best_step"]
    with open(f"./output/{run}/seed_{s}/models/step_{st}.pkl", "rb") as f:
        ck = pickle.load(f)
    P, A, F = ck["params"], np.asarray(ck["alphas"]), np.asarray(ck["Fs"][-2:])
    u = [
        np.asarray(
            compute_energy(X, jtu.tree_map(lambda x, k=k: x[k], P), batch_size=256)
        )
        for k in (0, 1)
    ]
    deltas[s] = (u[0] - F[0] - np.log(A[0])) - (u[1] - F[1] - np.log(A[1]))

out = f"./output/{run}/phylogeny"
os.makedirs(out, exist_ok=True)
with open(f"{out}/delta_by_seed.tsv", "w") as f:
    f.write("tree_name\t" + "\t".join(f"delta_seed{s}" for s in deltas) + "\n")
    f.writelines(
        nm + "\t" + "\t".join(f"{deltas[s][i]:.4f}" for s in deltas) + "\n"
        for i, nm in enumerate(names)
    )
print(f"Saved {out}/delta_by_seed.tsv")

rng = np.random.default_rng(0)
print("\nclusters at either end of the Δ ranking (query excluded): clades, fitch")
print("seed  n(Δ<0)  changes | n=32 c0 | n=32 c1 | n=128 c0 | n=128 c1")
for s, d in deltas.items():
    order = np.argsort(d[1:]) + 1
    cols = []
    for n in (32, 128):
        for side in (order[:n], order[-n:]):
            mem = np.zeros(N, bool)
            mem[side] = True
            cols.append(f"{n_clades(mem):>3} {fitch(mem.astype(int)):>3}")
    print(
        f"{s:<5} {int((d < 0).sum()):>6}  {fitch((d < 0).astype(int)):>7} | "
        + " | ".join(cols),
        flush=True,
    )

for p in args.confident:
    thr = np.log(p / (1 - p))
    print(f"\n== confident only: larger posterior > {p} (|Δ| > {thr:.1f})")
    print("seed  n(Δ<0)/n(Δ>0)  changes  shuffled  ratio")
    for s, d in deltas.items():
        st = np.where(np.abs(d) > thr, (d < 0).astype(int), -1)
        conf = st >= 0
        obs = fitch(st)
        sh = []
        for _ in range(50):
            t = st.copy()
            t[conf] = rng.permutation(st[conf])
            sh.append(fitch(t))
        print(
            f"{s:<5} {int((st == 1).sum()):>5}/{int((st == 0).sum()):<5}  {obs:>7}  "
            f"{np.mean(sh):8.1f}  {obs / np.mean(sh):.3f}",
            flush=True,
        )

if args.bootstrap:
    boot = []
    with open(args.bootstrap) as f:
        for ln in f:
            if ln.strip():
                boot.append(Tree(Phylo.read(io.StringIO(ln), "newick")))
            if len(boot) == args.n_boot:
                break
    print(f"\n== changes of the split Δ < 0 over {len(boot)} trees of {args.bootstrap}")
    print("seed  this tree  mean    min  max")
    for s, d in deltas.items():
        state = (d < 0).astype(int)
        b = np.array([t.fitch(state) for t in boot])
        print(
            f"{s:<5} {fitch(state):>9}  {b.mean():6.1f}  {b.min():>4} {b.max():>4}",
            flush=True,
        )
