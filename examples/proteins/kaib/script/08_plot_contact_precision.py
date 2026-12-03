import os

## must be set before jax is imported
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import argparse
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

from pottsmix.msa import int2aa
from pottsmix.potts import compute_energy

## shared style file at examples/presentation.mplstyle
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)

torch.set_grad_enabled(False)

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--name", type=str, required=True)
parser.add_argument(
    "--seed",
    type=int,
    help="random seed of the PottsMix run; default: best seed by validation log-likelihood",
)
parser.add_argument("--n_repeats", type=int, default=30)
parser.add_argument(
    "--ranking",
    help="a tree_name/value TSV in the row order of output/msa.pkl (e.g. delta.tsv of"
    " 22_independent_site_mixture.py), positive for component 0, to rank the sequences"
    " by instead of the Potts log-odds of --seed; outputs then go to its directory",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

name = args.name
random_seed = args.seed
lr = args.lr
T_init = args.T_init
anneal_steps = args.anneal_steps
n_repeats = args.n_repeats

dir_name = MIXTURE.dir_name(args)

## default to the best seed by validation log-likelihood, selected by
## 04_evaluate_pottsmix.py
if random_seed is None:
    with open(f"./output/{dir_name}/best_seed_and_step.yaml") as f:
        random_seed = int(yaml.safe_load(f)["best_seed"])

out_dir = (
    os.path.dirname(args.ranking)
    if args.ranking
    else f"./output/{dir_name}/seed_{random_seed}"
)

# ── Load model ────────────────────────────────────────────────────────────────
with open(f"./output/{dir_name}/seed_{random_seed}/best_step.yaml") as f:
    best_step = yaml.safe_load(f)["best_step"]

with open(
    f"./output/{dir_name}/seed_{random_seed}/models/step_{best_step}.pkl", "rb"
) as f:
    ckpt = pickle.load(f)
    params = ckpt["params"]
    alphas = ckpt["alphas"]
    ## Fs holds the free energies of every step so far; this step's are the last two
    Fs = ckpt["Fs"][-2:]

with open("./output/msa.pkl", "rb") as f:
    msa_data = pickle.load(f)
    msa = msa_data["msa"]
    ids = np.array(msa_data["ids"])

param0 = jtu.tree_map(lambda x: x[0], params)
param1 = jtu.tree_map(lambda x: x[1], params)
F0, F1 = Fs[0], Fs[1]
alpha0, alpha1 = alphas[0], alphas[1]

# ── Rank the MSA by log-odds ─────────────────────────────────────────────────────
u0 = compute_energy(msa, param0, batch_size=128)
u1 = compute_energy(msa, param1, batch_size=128)

log_p0 = np.log(alpha0) - np.array(u0 - F0)
log_p1 = np.log(alpha1) - np.array(u1 - F1)
## sort by log p(0 | x) - log p(1 | x), the log-odds of component 0, which orders the
## sequences as the posterior of component 0 does; the posterior itself rounds to
## exactly 1 for every sequence much more likely under component 0, and those ties
## would come out in MSA order
log_odds_0 = log_p0 - log_p1
if args.ranking:
    with open(args.ranking) as f:
        next(f)
        log_odds_0 = np.array([float(ln.split("\t")[1]) for ln in f if ln.strip()])
    assert len(log_odds_0) == len(msa)

query_seq = msa[0]
query_seq = "".join([int2aa(query_seq[j]) for j in range(query_seq.shape[0])])

log_odds_0 = log_odds_0[1:]
msa = msa[1:]
ids = ids[1:]

sorted_indices = np.argsort(-log_odds_0)
msa = msa[sorted_indices]
ids = ids[sorted_indices]

msa = [
    "".join([int2aa(msa[i][j]) for j in range(msa[i].shape[0])])
    for i in range(msa.shape[0])
]


# ── Helpers ───────────────────────────────────────────────────────────────────
def greedy_select(
    msa: list[tuple[str, str]], num_seqs: int, mode: str = "max"
) -> list[tuple[str, str]]:
    assert mode in ("max", "min")
    if len(msa) <= num_seqs:
        return msa
    array = np.array([list(seq) for _, seq in msa], dtype=np.bytes_).view(np.uint8)
    optfunc = np.argmax if mode == "max" else np.argmin
    all_indices = np.arange(len(msa))
    indices = [0]
    pairwise_distances = np.zeros((0, len(msa)))
    for _ in range(num_seqs - 1):
        dist = cdist(array[indices[-1:]], array, "hamming")
        pairwise_distances = np.concatenate([pairwise_distances, dist])
        shifted_distance = np.delete(pairwise_distances, indices, axis=1).mean(0)
        shifted_index = optfunc(shifted_distance)
        index = np.delete(all_indices, indices)[shifted_index]
        indices.append(index)
    return [msa[idx] for idx in sorted(indices)]


def predict_contacts(msa_input):
    _, _, tokens = msa_transformer_batch_converter([msa_input])
    tokens = tokens.to(next(msa_transformer.parameters()).device)
    return msa_transformer.predict_contacts(tokens)[0].cpu().numpy()


def process_cont_pred(cont_pred):
    cont_pred = cont_pred.copy()
    for i in range(L):
        for j in range(L):
            if abs(i - j) <= 6 or j <= i:
                cont_pred[i, j] = -np.inf
    thresh = np.sort(cont_pred.reshape(-1))[-L]
    return cont_pred >= thresh


def build_msa_subset(n, from_top=True):
    ## n sequences in all: the query and the n - 1 at that end of the ranking, as in
    ## 08_plot_msa_transformer.py
    if from_top:
        seqs = [query_seq] + msa[: n - 1]
        names = ["query"] + ids[: n - 1].tolist()
    else:
        seqs = [query_seq] + msa[-(n - 1) :]
        names = ["query"] + ids[-(n - 1) :].tolist()
    subset = [(names[i], seqs[i]) for i in range(len(seqs))]
    return greedy_select(subset, 128, mode="max")


def compute_cb_distance(res1, res2):
    def get_cb(res):
        for atom in res:
            if atom.name == "CB":
                return atom
        for atom in res:
            if atom.name == "CA":
                return atom
        raise ValueError(f"No CB or CA atom in residue {res.seqid}")

    return get_cb(res1).pos.dist(get_cb(res2).pos)


# ── Load MSA Transformer ──────────────────────────────────────────────────────
msa_transformer, msa_transformer_alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
if torch.cuda.is_available():
    msa_transformer = msa_transformer.eval().cuda()
else:
    msa_transformer = msa_transformer.eval()
msa_transformer_batch_converter = msa_transformer_alphabet.get_batch_converter()

# ── Load reference structures ─────────────────────────────────────────────────
with open("./script/conf.yaml") as f:
    config = yaml.safe_load(f)

state_label = {
    "2qke": "GS",
    "5jyt": "FS",
    "2lcl": "Active",
    "5ond": "Autoinhibited",
}


L = len(config["query_seq"][name])
pdb_id_0 = config["ref_structure"][name]["ref0"]["pdb_id"]
pdb_id_1 = config["ref_structure"][name]["ref1"]["pdb_id"]


def load_dist_matrix(pdb_id):
    structure = gemmi.read_structure(f"./data/{pdb_id}.cif")
    residues = list(structure[0][0].get_polymer())
    dist = np.full((L, L), np.inf)
    for res1 in residues:
        for res2 in residues:
            if res1 != res2:
                dist[res1.seqid.num - 1, res2.seqid.num - 1] = compute_cb_distance(
                    res1, res2
                )
    return dist


dist_ref0 = load_dist_matrix(pdb_id_0)
dist_ref1 = load_dist_matrix(pdb_id_1)

cont_ref0 = dist_ref0 <= 10
cont_ref1 = dist_ref1 <= 10
for i in range(L):
    for j in range(L):
        if abs(i - j) <= 6 or j <= i:
            cont_ref0[i, j] = False
            cont_ref1[i, j] = False

if name == "rfah":
    cont_ref0[:97, :97] = cont_ref1[:97, :97]

# ── Sweep MSA sizes ───────────────────────────────────────────────────────────
ns = (
    [8, 16, 32, 64, 128, 256, 512, 1024]
    if name == "kaib"
    else [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
)

# precision_0[i] = [prec vs ref0, prec vs ref1] for J0 pred at ns[i]
# precision_1[i] = [prec vs ref0, prec vs ref1] for J1 pred at ns[i]
precision_0, precision_1 = [], []

for n in ns:
    cp0 = process_cont_pred(predict_contacts(build_msa_subset(n, from_top=True)))
    cp1 = process_cont_pred(predict_contacts(build_msa_subset(n, from_top=False)))
    precision_0.append([cont_ref0[cp0].mean(), cont_ref1[cp0].mean()])
    precision_1.append([cont_ref0[cp1].mean(), cont_ref1[cp1].mean()])
    print(f"n={n:<5}: J0 prec={precision_0[-1]}, J1 prec={precision_1[-1]}")

precision_0 = np.array(precision_0)
precision_1 = np.array(precision_1)

# ── Random baseline sweep ─────────────────────────────────────────────────────
rng = np.random.default_rng(random_seed)
precision_r = []

for r in range(n_repeats):
    row = []
    for n in ns:
        idx = rng.choice(len(msa), n - 1, replace=False)
        msar = [("query", query_seq)] + [(ids[i], msa[i]) for i in idx]
        msar = greedy_select(msar, 128, mode="max")
        cp = process_cont_pred(predict_contacts(msar))
        row.append([cont_ref0[cp].mean(), cont_ref1[cp].mean()])
    precision_r.append(row)
    print(f"random repeat {r + 1}/{n_repeats} done")

precision_r = np.array(precision_r)  # (n_repeats, len(ns), 2)
precision_r_mean = precision_r.mean(axis=0)  # (len(ns), 2)
precision_r_std = precision_r.std(axis=0)

## the curves, for replotting: precision of each set against each reference, with
## the mean and standard deviation over the random repeats
_labels = [state_label[pdb_id_0.lower()], state_label[pdb_id_1.lower()]]
with open(f"{out_dir}/contact_precision_vs_size.csv", "w") as f:
    f.write("n,set,state,precision,std\n")
    for i, n in enumerate(ns):
        for k, lab in enumerate(_labels):
            f.write(f"{n},cluster_0,{lab},{precision_0[i, k]:.6f},0\n")
            f.write(f"{n},cluster_1,{lab},{precision_1[i, k]:.6f},0\n")
            f.write(
                f"{n},random,{lab},{precision_r_mean[i, k]:.6f},"
                f"{precision_r_std[i, k]:.6f}\n"
            )

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, (ax0, ax1, ax_r) = plt.subplots(
    1, 3, figsize=(21, 5), gridspec_kw={"wspace": 0.35}
)

xtick_labels = [f"$2^{{{int(np.log2(n))}}}$" for n in ns]

## precision of the contacts predicted from the sub-MSAs enriched in component 0
## (ax0) and in component 1 (ax1)
for ax, precision in [(ax0, precision_0), (ax1, precision_1)]:
    # random baseline underlay (mean ± std)
    for k, color in [(0, "tab:blue"), (1, "tab:orange")]:
        ax.fill_between(
            ns,
            precision_r_mean[:, k] - precision_r_std[:, k],
            precision_r_mean[:, k] + precision_r_std[:, k],
            color=color,
            alpha=0.15,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            ns,
            precision_r_mean[:, k],
            "--",
            color=color,
            alpha=0.6,
            zorder=2,
            label=f"{state_label[[pdb_id_0, pdb_id_1][k].lower()]} (random)",
        )

    ax.plot(
        ns,
        precision[:, 0],
        "o-",
        color="tab:blue",
        zorder=3,
        label=state_label[pdb_id_0.lower()],
    )
    ax.plot(
        ns,
        precision[:, 1],
        "s-",
        color="tab:orange",
        zorder=3,
        label=state_label[pdb_id_1.lower()],
    )
    ax.set_ylim(0, 1.05)
    ax.set_xscale("log")
    ax.set_xlabel("Number of sequences")
    ax.set_ylabel("Precision")
    ax.set_xticks(ns)
    ax.set_xticklabels(xtick_labels)
    handles, labels = ax.get_legend_handles_labels()
    legend_order = [2, 3, 0, 1]  # solid curves first, then random baselines
    ax.legend(
        [handles[i] for i in legend_order],
        [labels[i] for i in legend_order],
        fontsize=12,
        loc="lower right",
    )

ax_r.errorbar(
    ns,
    precision_r_mean[:, 0],
    yerr=precision_r_std[:, 0],
    fmt="o-",
    color="tab:blue",
    label=state_label[pdb_id_0.lower()],
)
ax_r.errorbar(
    ns,
    precision_r_mean[:, 1],
    yerr=precision_r_std[:, 1],
    fmt="s-",
    color="tab:orange",
    label=state_label[pdb_id_1.lower()],
)
ax_r.set_ylim(0, 1.05)
ax_r.set_xscale("log")
ax_r.set_xlabel("Number of sequences")
ax_r.set_ylabel("Precision")
ax_r.set_xticks(ns)
ax_r.set_xticklabels(xtick_labels)
ax_r.legend(fontsize=16, loc="lower right")

plt.savefig(
    f"{out_dir}/contact_precision_vs_size.png",
    dpi=300,
    bbox_inches="tight",
)
plt.savefig(
    f"{out_dir}/contact_precision_vs_size.pdf",
    dpi=300,
    bbox_inches="tight",
)
plt.savefig(
    f"{out_dir}/contact_precision_vs_size.eps",
    bbox_inches="tight",
)
