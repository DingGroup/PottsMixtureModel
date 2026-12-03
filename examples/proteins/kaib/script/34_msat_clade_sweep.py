"""MSA Transformer contacts of the Δ cluster against clade-matched sets, over a sweep of
clade thresholds.

The control of 11_msat_clade_controls.py (every member of the Δ cluster at end --side of
the ranking of seed --seed replaced by a random sequence of its own clade from outside
the cluster; clades from average-linkage clustering of the Hamming distances between the
aligned sequences, gaps included) at each identity threshold of --levels instead of 0.62
and 0.50 alone. When no sequence of a member's clade remains outside the cluster, the
replacement comes from the member's clade at the next lower threshold of --levels, then
from anywhere; how often is printed. Each set is the query and n - 1 sequences, reduced
to 128 by greedy diversity selection, as in 08_plot_msa_transformer.py; precision of the
top-L contacts with |i - j| > 6 against all the contacts of each reference state.

For each threshold, also prints the number of clades, their mean size, and the mean
identity of the replacements to the members they replace.

Writes output/<run>/seed_<seed>/identity_baseline/msat_clade_sweep.{csv,png}.
"""

import argparse
import csv
import os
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
from scipy.spatial.distance import cdist, pdist

from pottsmix.msa import int2aa
from pottsmix.potts import compute_energy

torch.set_grad_enabled(False)
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", default="kaib")
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--side", type=int, default=0)
parser.add_argument(
    "--levels", type=float, nargs="+", default=[0.80, 0.70, 0.62, 0.55, 0.50, 0.40]
)
parser.add_argument("--ns", type=int, nargs="+", default=[16, 32, 64, 128])
parser.add_argument("--n_repeats", type=int, default=30)
parser.add_argument(
    "--plot_only",
    action="store_true",
    help="redraw the figure from msat_clade_sweep.csv without predicting contacts",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
name, seed, run = args.name, args.seed, MIXTURE.dir_name(args)
levels = sorted(args.levels, reverse=True)

with open(f"./output/{run}/seed_{seed}/best_step.yaml") as f:
    best_step = yaml.safe_load(f)["best_step"]
with open(f"./output/{run}/seed_{seed}/models/step_{best_step}.pkl", "rb") as f:
    ckpt = pickle.load(f)
params, alphas, Fs = ckpt["params"], ckpt["alphas"], ckpt["Fs"][-2:]
with open("./output/msa.pkl", "rb") as f:
    md = pickle.load(f)
msa_int, ids = np.asarray(md["msa"]), np.array(md["ids"])
assert ids[0] == "query"
u = [
    np.asarray(compute_energy(msa_int, jtu.tree_map(lambda x, k=k: x[k], params), 128))
    for k in (0, 1)
]
## log-odds of component 0, as in 11_msat_clade_controls.py
log_odds_0 = (np.log(alphas[0]) - (u[0] - Fs[0])) - (np.log(alphas[1]) - (u[1] - Fs[1]))
X, sid = msa_int[1:], ids[1:]
N = len(X)
order = np.argsort(-log_odds_0[1:])
if args.side == 1:
    order = order[::-1]
seqs = ["".join(int2aa(int(a)) for a in row) for row in X]
query_seq = "".join(int2aa(int(a)) for a in msa_int[0])

D = pdist(X, "hamming")
Z = linkage(D, "average")
clades = {t: fcluster(Z, 1 - t, "distance") for t in levels}
for t in levels:
    sizes = np.bincount(clades[t])[1:]
    print(f"identity {t:.2f}: {len(sizes)} clades, mean size {sizes.mean():.1f}")


def ident(i, j):
    return float(np.mean(X[i] == X[j]))


if not args.plot_only:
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
targets = {
    f"{labels[k]}_all": (dist_matrix(f"./data/{refs[f'ref{k}']['pdb_id']}.cif") <= 10)
    & mask
    for k in (0, 1)
}


def greedy_select(msa, num_seqs):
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


def precision(idx):
    msa_in = [("query", query_seq)] + [(sid[i], seqs[i]) for i in idx]
    _, _, tok = converter([greedy_select(msa_in, 128)])
    cp = model.predict_contacts(tok.to(next(model.parameters()).device))[0]
    cp = np.where(mask, cp.cpu().numpy(), -np.inf)
    pred = np.zeros(L * L, bool)
    pred[np.argsort(cp.ravel())[::-1][:L]] = True
    pred = pred.reshape(L, L)
    return {k: float(t[pred].mean()) for k, t in targets.items()}


rng = np.random.default_rng(seed + 6000)


def clade_matched(cluster_idx, t):
    """Each member replaced by a random member of its own clade outside the cluster,
    else of its clade at the next lower threshold, else from anywhere."""
    inside = np.zeros(N, bool)
    inside[cluster_idx] = True
    used = np.zeros(N, bool)
    picked, n_up, n_any, sim = [], 0, 0, []
    for i in cluster_idx:
        choice = None
        for k, tt in enumerate(levels[levels.index(t) :]):
            lab = clades[tt]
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
        sim.append(ident(i, choice))
    return np.array(picked), n_up, n_any, float(np.mean(sim))


out = f"./output/{run}/seed_{seed}/identity_baseline"
rows = []
for n in [] if args.plot_only else args.ns:
    k = n - 1
    cluster = order[:k]
    rows.append({"arm": "delta", "level": "", "n": n, "rep": 0, **precision(cluster)})
    for t in levels:
        for r in range(args.n_repeats):
            idx, n_up, n_any, sim = clade_matched(cluster, t)
            rows.append(
                {
                    "arm": "clade",
                    "level": t,
                    "n": n,
                    "rep": r,
                    "n_coarser": n_up,
                    "n_anywhere": n_any,
                    "identity_to_member": sim,
                    **precision(idx),
                }
            )
    print(f"n={n} done", flush=True)

if args.plot_only:
    with open(f"{out}/msat_clade_sweep.csv") as f:
        for r in csv.DictReader(f):
            r["n"] = int(r["n"])
            r["level"] = float(r["level"]) if r["level"] else ""
            for k in list(r):
                if k.endswith("_all") or k in (
                    "n_coarser",
                    "n_anywhere",
                    "identity_to_member",
                ):
                    r[k] = float(r[k]) if r[k] != "" else ""
            rows.append(r)
else:
    os.makedirs(out, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{out}/msat_clade_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)

gs = f"{labels[0]}_all"
print(f"\nprecision against {gs}: Δ cluster, and clade-matched mean ± sd per threshold")
print("level  " + "  ".join(f"n={n:<9}" for n in args.ns) + "  fallback  identity")
print(
    "Δ      "
    + "  ".join(
        f"{next(r[gs] for r in rows if r['arm'] == 'delta' and r['n'] == n):<11.2f}"
        for n in args.ns
    )
)
for t in levels:
    cells, fb, sims = [], [], []
    for n in args.ns:
        sel = [
            r for r in rows if r["arm"] == "clade" and r["level"] == t and r["n"] == n
        ]
        v = np.array([r[gs] for r in sel])
        cells.append(f"{v.mean():.2f}±{v.std():.2f}  ")
        fb.append(np.mean([r["n_coarser"] + r["n_anywhere"] for r in sel]))
        sims.append(np.mean([r["identity_to_member"] for r in sel]))
    print(f"{t:<6.2f} " + " ".join(cells) + f"  {max(fb):6.1f}  {np.mean(sims):.2f}")

## precision against the ground state against threshold, one line per n
fig, ax = plt.subplots(figsize=(6.5, 4.6))
colors = plt.get_cmap("viridis")(np.linspace(0, 0.85, len(args.ns)))
for n, c in zip(args.ns, colors):
    m, s = [], []
    for t in levels:
        v = [
            r[gs]
            for r in rows
            if r["arm"] == "clade" and r["level"] == t and r["n"] == n
        ]
        m.append(np.mean(v))
        s.append(np.std(v))
    m, s = np.array(m), np.array(s)
    ax.plot(levels, m, "o-", color=c, label=f"n = {n}")
    ax.fill_between(levels, m - s, m + s, color=c, alpha=0.15, lw=0)
    d = next(r[gs] for r in rows if r["arm"] == "delta" and r["n"] == n)
    ax.axhline(d, color=c, ls=":", lw=1)
## random sets of the same sizes (11_msat_identity_controls.py), for reference
rnd = f"{out}/msat_identity_baseline.csv"
if os.path.exists(rnd):
    with open(rnd) as f:
        rr = [
            r
            for r in csv.DictReader(f)
            if r["arm"] == "random" and int(r["n"]) in args.ns
        ]
    v = np.array([float(r[gs]) for r in rr])
    ax.axhspan(v.mean() - v.std(), v.mean() + v.std(), color="0.85", zorder=0, lw=0)
    ax.axhline(v.mean(), color="0.5", ls="--", lw=1, zorder=0, label="random")
ax.invert_xaxis()
ax.set_xticks(levels, [f"{t:.0%}" for t in levels])
ax.set_xlabel("Clade threshold (identity)")
ax.set_ylabel(f"Precision ({labels[0]} contacts)")
ax.legend(fontsize=11, frameon=False)
fig.tight_layout()
for ext in ("png", "pdf", "eps"):
    fig.savefig(f"{out}/msat_clade_sweep.{ext}", dpi=300)
print(f"Saved {out}/msat_clade_sweep.{{csv,png,pdf,eps}}")
