"""MSA Transformer contacts of the Δ clusters against sequence-identity controls.

Asks whether the clusters at the two ends of the Δ ranking carry fold-specific
couplings that sequences equally similar to the query do not. Every set of size n is,
as in 08_plot_msa_transformer.py, the query plus n - 1 sequences, reduced to 128 by
the greedy diversity selection; below, "n sequences" means those n - 1 and the query.
Arms:

  delta_0, delta_1      the n sequences at each end of the Δ ranking
  ident_top, ident_bot  the n sequences most / least identical to the query
  matched_0, matched_1  n sequences from outside the Δ cluster with the same
                        distribution of identity to the query (stratified in bins of
                        0.02), --n_repeats draws
  random                n sequences drawn at random, --n_repeats draws
  covmatched_0, _1      n sequences from outside the Δ cluster with the same gap
                        pattern as its members over the --cov_window positions (85-95
                        by default, the C-terminal end of KaiB's fold-switching
                        region) and the closest identity to the query available,
                        --n_repeats draws; n_inexact counts members with no exact
                        gap-pattern match outside the cluster

Identity to the query is the fraction of the query's non-gap positions with the same
residue. Precision of the top-L contacts with |i-j| > 6 is computed against all the
contacts of each reference and against the contacts specific to it; for RfaH, also
against the contacts of the transient-state model data/intermediate_state_2.pdb, all
of them and those of neither stable state.

Writes output/<run>/seed_<seed>/identity_baseline/msat_identity_baseline.{csv,png}.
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
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from pottsmix.msa import int2aa
from pottsmix.potts import compute_energy

torch.set_grad_enabled(False)

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--n_repeats", type=int, default=30)
parser.add_argument(
    "--cov_window",
    type=int,
    nargs=2,
    default=[85, 95],
    help="positions (1-based, inclusive) whose gap pattern coverage-matched sets keep",
)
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


bins = np.floor(ident / 0.02).astype(int)
rng = np.random.default_rng(seed)
## a separate stream, so that adding this arm leaves the other draws unchanged
rng_cov = np.random.default_rng(seed + 1000)
cov_gap = X[:, args.cov_window[0] - 1 : args.cov_window[1]] == 0


def matched(cluster_idx):
    """Same identity-to-query distribution as the cluster, drawn from outside it."""
    outside = np.setdiff1d(np.arange(N), cluster_idx)
    picked = []
    for b in bins[cluster_idx]:
        pool = np.setdiff1d(outside[bins[outside] == b], picked)
        w = 1
        while len(pool) == 0:  ## widen to neighbouring bins if this one is used up
            pool = np.setdiff1d(outside[np.abs(bins[outside] - b) <= w], picked)
            w += 1
        picked.append(rng.choice(pool))
    return np.array(picked)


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


ns = [8, 16, 32, 64, 128, 256, 512, 1024]
ident_order = np.argsort(-ident)
rows = []
for n in ns:
    k = n - 1  ## the query plus n - 1 sequences, as in 08_plot_msa_transformer.py
    arms = {
        "delta_0": order[:k],
        "delta_1": order[-k:],
        "ident_top": ident_order[:k],
        "ident_bot": ident_order[-k:],
    }
    for arm, idx in arms.items():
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
        for arm, idx in (
            ("matched_0", matched(order[:k])),
            ("matched_1", matched(order[-k:])),
            ("random", rng.choice(N, k, replace=False)),
        ):
            rows.append(
                {
                    "arm": arm,
                    "n": n,
                    "rep": r,
                    "mean_identity": ident[idx].mean(),
                    **precision(idx),
                }
            )
        for side, cl in ((0, order[:k]), (1, order[-k:])):
            idx, n_inexact = coverage_matched(cl, rng_cov)
            rows.append(
                {
                    "arm": f"covmatched_{side}",
                    "n": n,
                    "rep": r,
                    "mean_identity": ident[idx].mean(),
                    **precision(idx),
                    "n_inexact": n_inexact,
                }
            )
    print(f"n={n} done", flush=True)

out = f"./output/{run}/seed_{seed}/identity_baseline"
os.makedirs(out, exist_ok=True)
with open(f"{out}/msat_identity_baseline.csv", "w", newline="") as f:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    w = csv.DictWriter(f, fieldnames=fields, restval="")
    w.writeheader()
    w.writerows(rows)


def summary(arm, key):
    m, s = [], []
    for n in ns:
        v = [r[key] for r in rows if r["arm"] == arm and r["n"] == n]
        m.append(np.mean(v))
        s.append(np.std(v))
    return np.array(m), np.array(s)


ARMS = [
    "delta_0",
    "delta_1",
    "ident_top",
    "ident_bot",
    "matched_0",
    "matched_1",
    "covmatched_0",
    "covmatched_1",
    "random",
]
print(f"\nSpearman(Δ, identity to query) = {rho:.3f}")
for key in targets:
    print(f"\nprecision vs {key}")
    print("n      " + "  ".join(f"{a:>10}" for a in ARMS))
    cols = {a: summary(a, key) for a in ARMS}
    for i, n in enumerate(ns):
        print(
            f"{n:<6} "
            + "  ".join(
                f"{cols[a][0][i]:>5.2f}±{cols[a][1][i]:.2f}"
                if a.startswith(("matched", "covmatched", "random"))
                else f"{cols[a][0][i]:>10.2f}"
                for a in cols
            )
        )
print("\nmean identity to query")
for a in [
    "delta_0",
    "delta_1",
    "ident_top",
    "ident_bot",
    "matched_0",
    "covmatched_0",
    "random",
]:
    print(
        f"{a:<10} "
        + " ".join(f"{summary(a, 'mean_identity')[0][i]:.2f}" for i in range(len(ns)))
    )

fig, axes = plt.subplots(1, len(targets), figsize=(5 * len(targets), 4.2), sharex=True)
style = {
    "delta_0": ("tab:blue", "-", "Δ cluster 0"),
    "delta_1": ("tab:orange", "-", "Δ cluster 1"),
    "ident_top": ("tab:purple", "--", "most identical"),
    "ident_bot": ("tab:brown", "--", "least identical"),
    "matched_0": ("tab:blue", ":", "identity-matched to cluster 0"),
    "matched_1": ("tab:orange", ":", "identity-matched to cluster 1"),
    "covmatched_0": ("tab:cyan", "-.", "coverage-matched to cluster 0"),
    "covmatched_1": ("gold", "-.", "coverage-matched to cluster 1"),
    "random": ("0.5", ":", "random"),
}
for ax, key in zip(axes, targets):
    for arm, (c, ls, lab) in style.items():
        m, s = summary(arm, key)
        ax.plot(ns, m, ls, color=c, marker="o", ms=3, label=lab)
        if arm.startswith(("matched", "covmatched", "random")):
            ax.fill_between(ns, m - s, m + s, color=c, alpha=0.12, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_title(f"vs {key.replace('_', ' ')}")
    ax.set_xlabel("n")
axes[0].set_ylabel("top-L precision")
axes[0].legend(fontsize=7)
fig.suptitle(f"{name} seed {seed}: Spearman(Δ, identity to query) = {rho:.2f}")
fig.tight_layout()
fig.savefig(f"{out}/msat_identity_baseline.png", dpi=150)
print(f"Saved {out}/msat_identity_baseline.{{csv,png}}")
