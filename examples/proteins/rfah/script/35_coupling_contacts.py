"""State-specific contacts among the top coupling pairs of every Potts mixture fit and of
the single Potts model.

For each seed of the Potts mixture (at its step of maximum validation log-likelihood)
and for the single Potts model, the coupling pairs of each component are scored as in
05_plot_pottsmix.py (zero-sum gauge over the 20 amino acids, Frobenius norm, APC), and
the top L/3 pairs with |i - j| > 6 are compared with the CB-CB (CA for glycine) <= 10 A
contacts of the two reference states. As in 05_plot_pottsmix.py, the NTD block of the
active-state distances (2LCL resolves only the CTD) is taken from the autoinhibited
structure (5OND), so that NTD contacts are shared. Each pair is counted as a contact
specific to the active state (A-only), specific to the autoinhibited state (AI-only),
shared, or not a contact of either state.

With --align_to, the components of every seed are relabelled so that its Δ ranking
agrees with that of seed --align_to, as in 10_summarize_seeds_af2.py; J_0 is then, for
every seed, the component on the side of cluster 0 of that seed.

Also prints the number expected by chance (the top pairs drawn at random from all pairs
with |i - j| > 6) and the hypergeometric tail probability of each state-specific count.

Writes output/<run>/coupling_contacts.tsv.
"""

import argparse
import pickle

import gemmi
import numpy as np
import yaml
from run_options import MIXTURE, POTTS
from scipy.stats import hypergeom, spearmanr

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["rfah"])
parser.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
parser.add_argument(
    "--align_to",
    type=int,
    default=9,
    help="relabel each seed's components so that its Δ ranking agrees with this seed's",
)
parser.add_argument(
    "--flips",
    help="a table of seed and flip columns (37_orient_by_family.py) giving the"
    " relabelling of every seed's components; overrides --align_to",
)
MIXTURE.add_arguments(parser)
## the single Potts model is read with the same L2 penalty as the mixture (Methods);
## its run options are given here because --l2_h and --l2_J set the mixture's run
parser.add_argument(
    "--potts_l2_h", type=float, default=1e-4, help="l2_h of the single Potts run"
)
parser.add_argument(
    "--potts_l2_J", type=float, default=1e-3, help="l2_J of the single Potts run"
)
args = parser.parse_args()

run = MIXTURE.dir_name(args)
CONTACT_CUTOFF = 10.0  ## A
MIN_SEP = 6  ## pairs with |i - j| > MIN_SEP
NTD_END = 97  ## residues before this index are the NTD, the same fold in both states

with open("./script/conf.yaml") as f:
    config = yaml.safe_load(f)
L = len(config["query_seq"][args.name])
pdb_0 = config["ref_structure"][args.name]["ref0"]["pdb_id"]  ## active
pdb_1 = config["ref_structure"][args.name]["ref1"]["pdb_id"]  ## autoinhibited

with open("./output/msa.pkl", "rb") as f:
    positions_kept = pickle.load(f)["positions_kept"]


def cb_atom(res):
    for name in ("CB", "CA"):
        for atom in res:
            if atom.name == name:
                return atom
    raise ValueError(f"No CB or CA atom in residue {res.seqid}")


def cb_distances(pdb_id):
    """CB-CB distance matrix in full sequence coordinates; inf where unresolved."""
    residues = list(gemmi.read_structure(f"./data/{pdb_id}.cif")[0][0].get_polymer())
    dist = np.full((L, L), np.inf)
    for r1 in residues:
        for r2 in residues:
            if r1.seqid.num != r2.seqid.num:
                dist[r1.seqid.num - 1, r2.seqid.num - 1] = cb_atom(r1).pos.dist(
                    cb_atom(r2).pos
                )
    return dist


ii, jj = np.indices((L, L))
pair_mask = (jj - ii) > MIN_SEP
dist_0, dist_1 = cb_distances(pdb_0), cb_distances(pdb_1)
dist_0[:NTD_END, :NTD_END] = dist_1[:NTD_END, :NTD_END]
cont_0 = (dist_0 <= CONTACT_CUTOFF) & pair_mask
cont_1 = (dist_1 <= CONTACT_CUTOFF) & pair_mask
categories = {
    "A_only": cont_0 & ~cont_1,
    "AI_only": cont_1 & ~cont_0,
    "shared": cont_0 & cont_1,
    "none": pair_mask & ~cont_0 & ~cont_1,
}


def top_pairs(J):
    """Top L_kept/3 pairs of a coupling tensor J[a, b, i, j], in full sequence coordinates."""
    J = np.asarray(J)
    Lk = J.shape[-1]
    F = np.zeros((Lk, Lk))
    for i in range(Lk):
        for j in range(i + 1, Lk):
            B = J[1:, 1:, i, j]  ## the 20 amino acids, gap left out
            B = B - B.mean(0, keepdims=True) - B.mean(1, keepdims=True) + B.mean()
            F[i, j] = F[j, i] = np.sqrt(np.sum(B * B))
    S = F - np.outer(F.mean(1), F.mean(0)) / F.mean()
    a, b = np.indices(S.shape)
    S[(b - a) <= MIN_SEP] = -np.inf
    S[b <= a] = -np.inf
    cutoff = np.sort(S.ravel())[-(Lk // 3)]
    kept = np.asarray(positions_kept)
    top = np.zeros((L, L), dtype=bool)
    sel = np.argwhere(S >= cutoff)
    top[kept[sel[:, 0]], kept[sel[:, 1]]] = True
    return top


def counts(J):
    top = top_pairs(J)
    return int(top.sum()), {k: int((top & m).sum()) for k, m in categories.items()}


def alignment_flips(align_to):
    """As in 10_summarize_seeds_af2.py, from 12_tree_stats.py's delta_by_seed.tsv."""
    with open(f"./output/{run}/phylogeny/delta_by_seed.tsv") as f:
        header = f.readline().rstrip("\n").split("\t")
        vals = np.array(
            [[float(x) for x in ln.split("\t")[1:]] for ln in f if ln.strip()]
        )
    seeds = [int(h.replace("delta_seed", "")) for h in header[1:]]
    ref = vals[1:, seeds.index(align_to)]
    return {s: int(spearmanr(vals[1:, i], ref)[0] < 0) for i, s in enumerate(seeds)}


n_pairs = int(pair_mask.sum())
n_gs = int(categories["A_only"].sum())
n_fs = int(categories["AI_only"].sum())
print(f"pairs with |i - j| > {MIN_SEP}: {n_pairs}")
print(f"A-only {n_gs}, AI-only {n_fs}, shared {int(categories['shared'].sum())}")

rows = []
def read_flips(path):
    """Per seed, 1 if its components are to be swapped, from a seed/flip table."""
    import pandas as pd

    t = pd.read_csv(path, sep="\t")
    return dict(zip(t["seed"].astype(int), t["flip"].astype(int)))


flips = (
    read_flips(args.flips)
    if args.flips
    else alignment_flips(args.align_to) if args.align_to is not None else {}
)
with open(f"./output/{run}/ll_logs.pkl", "rb") as f:
    ll_val_log = pickle.load(f)["ll_val_log"]
for seed in args.seeds:
    step = int(np.argmax(ll_val_log[seed]))
    with open(f"./output/{run}/seed_{seed}/models/step_{step}.pkl", "rb") as f:
        J = np.asarray(pickle.load(f)["params"]["J"])
    for k in (0, 1):
        n_top, c = counts(J[k ^ flips.get(seed, 0)])
        rows.append((f"seed_{seed}", f"J{k}", n_top, c))

potts_args = {**POTTS.defaults, "l2_h": args.potts_l2_h, "l2_J": args.potts_l2_J}
potts_run = POTTS.dir_name(argparse.Namespace(**potts_args))
print(f"single Potts run: ./output/{potts_run}")
with open(f"./output/{potts_run}/seed_0/best_step.yaml") as f:
    best = yaml.safe_load(f)
step = int(best["best_step"] if isinstance(best, dict) else best)
with open(f"./output/{potts_run}/seed_0/models/step_{step}.pkl", "rb") as f:
    J = np.asarray(pickle.load(f)["params"]["J"])
n_top, c = counts(J[0] if J.ndim == 5 else J)
rows.append(("single_potts", "J", n_top, c))

n_top = rows[0][2]
print(
    f"expected by chance in the top {n_top}: A-only {n_top * n_gs / n_pairs:.1f},"
    f" AI-only {n_top * n_fs / n_pairs:.1f}"
)
out = f"./output/{run}/coupling_contacts.tsv"
with open(out, "w") as f:
    f.write("model\tcomponent\tn_top\tA_only\tAI_only\tshared\tnone\tp_A\tp_AI\n")
    for model, comp, n, c in rows:
        p_gs = hypergeom.sf(c["A_only"] - 1, n_pairs, n_gs, n)
        p_fs = hypergeom.sf(c["AI_only"] - 1, n_pairs, n_fs, n)
        f.write(
            f"{model}\t{comp}\t{n}\t{c['A_only']}\t{c['AI_only']}\t{c['shared']}"
            f"\t{c['none']}\t{p_gs:.2g}\t{p_fs:.2g}\n"
        )
        print(
            f"{model:>13} {comp}: A-only {c['A_only']:2d} (p {p_gs:.2g})"
            f"  AI-only {c['AI_only']:2d} (p {p_fs:.2g})"
            f"  shared {c['shared']:2d}  none {c['none']:2d}"
        )
print(f"Wrote {out}")
