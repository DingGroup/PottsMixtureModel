"""MSA Transformer contacts of the Δ clusters against clade-matched controls.

Asks whether the fold-specific couplings of a Δ cluster belong to whole lineages:
every sequence of the cluster is replaced by a random sequence of the same clade from
outside the cluster, and the contacts of the replacement cluster are compared with
those of the Δ cluster. Clades are cut from an average-linkage tree of Hamming
distances between the aligned sequences (gaps included) at sequence identity 0.62 and
0.50. When a whole clade lies inside the Δ cluster, the replacement comes from the
next coarser clade (0.50), then from anywhere; how often is printed. Arms, each with
the query prepended, n sequences in all (the query plus n - 1, as in
08_plot_msa_transformer.py), reduced to 128 sequences as in step 08:

  delta_0, delta_1                the n sequences at each end of the Δ ranking
  clade62_0, clade62_1            clade-matched at identity 0.62, --n_repeats draws
  clade50_0, clade50_1            clade-matched at identity 0.50, --n_repeats draws

Precision of the top-L contacts with |i-j| > 6 is computed against all the contacts of
each reference and against the contacts specific to it; for RfaH, also against the
contacts of the transient-state model data/intermediate_state_2.pdb, all of them and
those of neither stable state.

With --clades tree, the clades are instead the largest subtrees of the IQ-TREE tree
(midpoint-rooted) in which, at every internal node, the two sides have at least
that mean identity, the rule of average linkage.

Writes output/<run>/seed_<seed>/identity_baseline/msat_clade_baseline.{csv,png}, or
msat_clade_baseline_tree.{csv,png} with --clades tree.
"""

import os

## must be set before jax is imported
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import argparse
import csv
import pickle

import esm
import gemmi
import jax.tree_util as jtu
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from run_options import MIXTURE
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import spearmanr

from pottsmix.msa import int2aa
from pottsmix.potts import compute_energy

torch.set_grad_enabled(False)

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--n_repeats", type=int, default=30)
parser.add_argument(
    "--clades",
    choices=["upgma", "tree"],
    default="upgma",
    help="clades cut from an average-linkage tree of the MSA (upgma), or the largest"
    " subtrees of --tree whose internal nodes all join sides of at least the threshold"
    " mean identity (tree)",
)
parser.add_argument("--tree", default="./output/phylogeny/iqtree/tree.treefile")
MIXTURE.add_arguments(parser)
args = parser.parse_args()
name, seed, run = args.name, args.seed, MIXTURE.dir_name(args)

with open(f"./output/{run}/seed_{seed}/best_step.yaml") as f:
    best_step = yaml.safe_load(f)["best_step"]
with open(f"./output/{run}/seed_{seed}/models/step_{best_step}.pkl", "rb") as f:
    ckpt = pickle.load(f)
params, alphas, Fs = ckpt["params"], ckpt["alphas"], ckpt["Fs"][-2:]
with open("./output/msa.pkl", "rb") as f:
    md = pickle.load(f)
msa_int = np.asarray(md["msa"])
ids = np.array(md["ids"])

p0 = jtu.tree_map(lambda x: x[0], params)
p1 = jtu.tree_map(lambda x: x[1], params)
u0 = np.asarray(compute_energy(msa_int, p0, batch_size=128))
u1 = np.asarray(compute_energy(msa_int, p1, batch_size=128))
## log-odds of component 0, as in 08_plot_contact_precision.py; Δ = -log_odds_0
log_odds_0 = (np.log(alphas[0]) - (u0 - Fs[0])) - (np.log(alphas[1]) - (u1 - Fs[1]))

assert ids[0] == "query"
q = msa_int[0]
nongap = q != 0
identity = ((msa_int == q) & nongap).sum(1) / nongap.sum()

## everything below excludes the query, which is prepended to every cluster
lo, X, ident, sid = log_odds_0[1:], msa_int[1:], identity[1:], ids[1:]
N = len(X)
order = np.argsort(-lo)  ## most component-0-like first
rho, pval = spearmanr(-lo, ident)
print(f"seed {seed}: Spearman(Δ, identity to query) = {rho:.3f} (p = {pval:.1e})")

seqs = ["".join(int2aa(int(a)) for a in row) for row in X]
query_seq = "".join(int2aa(int(a)) for a in q)


def greedy_select(msa, num_seqs):
    """Keep the first sequence, then add the one farthest on average (Hamming)."""
    if len(msa) <= num_seqs:
        return msa
    arr = np.array([list(s) for _, s in msa], dtype=np.bytes_).view(np.uint8)
    all_idx = np.arange(len(msa))
    idx = [0]
    pd = np.zeros((0, len(msa)))
    for _ in range(num_seqs - 1):
        pd = np.concatenate([pd, cdist(arr[idx[-1:]], arr, "hamming")])
        sd = np.delete(pd, idx, axis=1).mean(0)
        idx.append(np.delete(all_idx, idx)[np.argmax(sd)])
    return [msa[i] for i in sorted(idx)]


model, alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
model = model.eval().cuda() if torch.cuda.is_available() else model.eval()
converter = alphabet.get_batch_converter()

with open("./script/conf.yaml") as f:
    config = yaml.safe_load(f)
L = len(config["query_seq"][name])
STATE = {"2QKE": "GS", "5JYT": "FS", "2LCL": "Active", "5OND": "Autoinhibited"}
refs = config["ref_structure"][name]
labels = [STATE[refs[k]["pdb_id"].upper()] for k in ("ref0", "ref1")]


def cb(res):
    for a in res:
        if a.name == "CB":
            return a
    return next(a for a in res if a.name == "CA")


def dist_matrix(path):
    residues = list(gemmi.read_structure(path)[0][0].get_polymer())
    d = np.full((L, L), np.inf)
    for r1 in residues:
        for r2 in residues:
            if r1 != r2:
                d[r1.seqid.num - 1, r2.seqid.num - 1] = cb(r1).pos.dist(cb(r2).pos)
    return d


mask = np.triu(np.ones((L, L), bool), k=7)
c0 = (dist_matrix(f"./data/{refs['ref0']['pdb_id']}.cif") <= 10) & mask
c1 = (dist_matrix(f"./data/{refs['ref1']['pdb_id']}.cif") <= 10) & mask
if name == "rfah":
    ## the NTD fold is shared; 2LCL holds only the CTD
    c0[:97, :97] = c1[:97, :97]
targets = {
    f"{labels[0]}_all": c0,
    f"{labels[1]}_all": c1,
    f"{labels[0]}_spec": c0 & ~c1,
    f"{labels[1]}_spec": c1 & ~c0,
}
if name == "rfah":
    ## the transient state, as the main-text model data/intermediate_state_2.pdb (a
    ## full-length prediction); its specific contacts are those of neither stable state
    ct = (dist_matrix("./data/intermediate_state_2.pdb") <= 10) & mask
    targets["Transient_all"] = ct
    targets["Transient_spec"] = ct & ~c0 & ~c1


def precision(cluster_idx):
    msa_in = [("query", query_seq)] + [(sid[i], seqs[i]) for i in cluster_idx]
    msa_in = greedy_select(msa_in, 128)
    _, _, tok = converter([msa_in])
    cp = model.predict_contacts(tok.to(next(model.parameters()).device))[0]
    cp = np.where(mask, cp.cpu().numpy(), -np.inf)
    top = np.argsort(cp.ravel())[::-1][:L]
    pred = np.zeros(L * L, bool)
    pred[top] = True
    pred = pred.reshape(L, L)
    return {k: float(t[pred].mean()) for k, t in targets.items()}


def tree_clades(path, X, thresholds):
    """Clades of a tree, by the rule of average linkage: of the tree midpoint-rooted,
    the largest subtrees in which, at every internal node, the sequences on either
    side have a mean identity (1 - Hamming distance, gaps included, as the
    average-linkage clades) of at least the threshold. Leaves s1, s2, ... of
    12_build_tree.py are rows 0, 1, ... of X (s0, the query, is left out)."""
    import sys

    from Bio import Phylo

    sys.setrecursionlimit(100000)
    tree = Phylo.read(path, "newick")
    tree.root_at_midpoint()
    ident = 1 - squareform(pdist(X, "hamming"))
    leaves, cross = {}, {}
    for c in tree.find_clades(order="postorder"):
        if c.is_terminal():
            k = int(c.name[1:]) - 1
            leaves[id(c)] = [k] if k >= 0 else []
            continue
        kids = [leaves[id(k)] for k in c.clades if leaves[id(k)]]
        t, m = 0.0, 0
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                t += ident[np.ix_(kids[i], kids[j])].sum()
                m += len(kids[i]) * len(kids[j])
        ## mean identity between the sides joined at this node
        cross[id(c)] = t / m if m else 1.0
        leaves[id(c)] = [k for kid in kids for k in kid]
    out = {}
    for thr in thresholds:
        ok = {}
        for c in tree.find_clades(order="postorder"):
            ok[id(c)] = c.is_terminal() or (
                cross[id(c)] >= thr and all(ok[id(k)] for k in c.clades)
            )
        label = np.zeros(len(X), int)
        next_label = [1]

        def assign(c, ok=ok, label=label, next_label=next_label):
            if not leaves[id(c)]:
                return
            if ok[id(c)]:
                label[leaves[id(c)]] = next_label[0]
                next_label[0] += 1
            else:
                for k in c.clades:
                    assign(k)

        assign(tree.root)
        out[thr] = label
    return out


if args.clades == "upgma":
    Z = linkage(pdist(X, "hamming"), "average")
    clades = {t: fcluster(Z, 1 - t, "distance") for t in (0.62, 0.50)}
else:
    clades = tree_clades(args.tree, X, (0.62, 0.50))
print({t: len(set(c)) for t, c in clades.items()}, "clades at identity 0.62, 0.50")
rng = np.random.default_rng(seed)
fallback = {}


def clade_matched(cluster_idx, t):
    """Each member replaced by a random member of its own clade outside the cluster."""
    inside = np.zeros(N, bool)
    inside[cluster_idx] = True
    used = np.zeros(N, bool)
    picked, n_up, n_any = [], 0, 0
    for i in cluster_idx:
        levels = [clades[t]] + ([clades[0.50]] if t != 0.50 else [])
        choice = None
        for k, lab in enumerate(levels):
            pool = np.flatnonzero((lab == lab[i]) & ~inside & ~used)
            if len(pool):
                choice = rng.choice(pool)
                n_up += k > 0
                break
        if choice is None:
            choice = rng.choice(np.flatnonzero(~inside & ~used))
            n_any += 1
        used[choice] = True
        picked.append(choice)
    return np.array(picked), n_up, n_any


ns = [8, 16, 32, 64, 128, 256, 512, 1024]
rows = []
for n in ns:
    k = n - 1  ## the query plus n - 1 sequences, as in 08_plot_msa_transformer.py
    for arm, idx in (("delta_0", order[:k]), ("delta_1", order[-k:])):
        rows.append(
            {
                "arm": arm,
                "n": n,
                "rep": 0,
                "mean_identity": ident[idx].mean(),
                **precision(idx),
            }
        )
    for r in range(args.n_repeats):
        for side, cl_idx in ((0, order[:k]), (1, order[-k:])):
            for t in (0.62, 0.50):
                idx, n_up, n_any = clade_matched(cl_idx, t)
                arm = f"clade{int(t * 100)}_{side}"
                fallback.setdefault((arm, n), []).append((n_up, n_any))
                rows.append(
                    {
                        "arm": arm,
                        "n": n,
                        "rep": r,
                        "mean_identity": ident[idx].mean(),
                        **precision(idx),
                    }
                )
    print(f"n={n} done", flush=True)

print(
    "\nmean number of members re-drawn from a coarser clade / from anywhere, per draw"
)
for (arm, n), v in sorted(fallback.items()):
    v = np.array(v)
    print(
        f"{arm:<9} n={n:<5} coarser {v[:, 0].mean():6.1f}  anywhere {v[:, 1].mean():6.1f}"
    )

out = f"./output/{run}/seed_{seed}/identity_baseline"
os.makedirs(out, exist_ok=True)
suffix = "" if args.clades == "upgma" else "_tree"
with open(f"{out}/msat_clade_baseline{suffix}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def summary(arm, key):
    m, s = [], []
    for n in ns:
        v = [r[key] for r in rows if r["arm"] == arm and r["n"] == n]
        m.append(np.mean(v))
        s.append(np.std(v))
    return np.array(m), np.array(s)


ARMS = ["delta_0", "clade62_0", "clade50_0", "delta_1", "clade62_1", "clade50_1"]
for key in targets:
    print(f"\nprecision vs {key}")
    print("n      " + "  ".join(f"{a:>10}" for a in ARMS))
    cols = {a: summary(a, key) for a in ARMS}
    for i, n in enumerate(ns):
        print(
            f"{n:<6} "
            + "  ".join(
                f"{cols[a][0][i]:>5.2f}±{cols[a][1][i]:.2f}"
                if a.startswith("clade")
                else f"{cols[a][0][i]:>10.2f}"
                for a in cols
            )
        )
print("\nmean identity to query")
for a in ARMS:
    print(
        f"{a:<10} "
        + " ".join(f"{summary(a, 'mean_identity')[0][i]:.2f}" for i in range(len(ns)))
    )

fig, axes = plt.subplots(1, len(targets), figsize=(5 * len(targets), 4.2), sharex=True)
style = {
    "delta_0": ("tab:blue", "-", "Δ cluster 0"),
    "clade62_0": ("tab:blue", "--", "clade-matched (0.62) to 0"),
    "clade50_0": ("tab:blue", ":", "clade-matched (0.50) to 0"),
    "delta_1": ("tab:orange", "-", "Δ cluster 1"),
    "clade62_1": ("tab:orange", "--", "clade-matched (0.62) to 1"),
    "clade50_1": ("tab:orange", ":", "clade-matched (0.50) to 1"),
}
for ax, key in zip(axes, targets):
    for arm, (c, ls, lab) in style.items():
        m, s = summary(arm, key)
        ax.plot(ns, m, ls, color=c, marker="o", ms=3, label=lab)
        if arm.startswith("clade"):
            ax.fill_between(ns, m - s, m + s, color=c, alpha=0.12, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_title(f"vs {key.replace('_', ' ')}")
    ax.set_xlabel("n")
axes[0].set_ylabel("top-L precision")
axes[0].legend(fontsize=7)
fig.suptitle(f"{name} seed {seed}: Δ clusters vs clade-matched clusters")
fig.tight_layout()
fig.savefig(f"{out}/msat_clade_baseline{suffix}.png", dpi=150)
print(f"Saved {out}/msat_clade_baseline{suffix}.{{csv,png}}")
