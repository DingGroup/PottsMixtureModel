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

# ── Args ─────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="MSA Transformer contact maps for KaiB")
parser.add_argument(
    "--name",
    type=str,
    choices=["kaib"],
    help="name of the protein family (this script only supports kaib)",
    required=True,
)
parser.add_argument(
    "--seed",
    type=int,
    help="random seed of the PottsMix run; default: best seed by validation log-likelihood",
)
parser.add_argument(
    "--step",
    type=int,
    help=(
        "EM step of the model to use, e.g. of a run still training; default: the "
        "best step from 04_evaluate_pottsmix.py. Outputs then end in _step<step>"
    ),
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

name = args.name
random_seed = args.seed

lr = args.lr
T_init = args.T_init
anneal_steps = args.anneal_steps

## CB-CB distance (in Angstrom) below which a residue pair counts as in contact; the
## same threshold decides contacts in both reference structures, so a contact is
## state-specific exactly when it is present in one map and absent from the other
CONTACT_CUTOFF = 10.0

dir_name = MIXTURE.dir_name(args)

## default to the best seed by validation log-likelihood, selected by
## 04_evaluate_pottsmix.py
if random_seed is None:
    with open(f"./output/{dir_name}/best_seed_and_step.yaml") as f:
        random_seed = int(yaml.safe_load(f)["best_seed"])

# ── Load model ────────────────────────────────────────────────────────────────
if args.step is None:
    with open(f"./output/{dir_name}/seed_{random_seed}/best_step.yaml") as f:
        best_step = yaml.safe_load(f)["best_step"]
    out_suffix = ""
else:
    best_step = args.step
    out_suffix = f"_step{args.step}"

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
    positions_kept = msa_data["positions_kept"]

param0 = jtu.tree_map(lambda x: x[0], params)
param1 = jtu.tree_map(lambda x: x[1], params)
F0, F1 = Fs[0], Fs[1]
alpha0, alpha1 = alphas[0], alphas[1]

# ── Rank the MSA by the log-odds of component 0 ──────────────────────────────────────────
u0 = compute_energy(msa, param0, batch_size=128)
u1 = compute_energy(msa, param1, batch_size=128)

x_data = u0 - F0
y_data = u1 - F1

log_p0 = np.log(alpha0) - np.array(x_data)
log_p1 = np.log(alpha1) - np.array(y_data)
## sort by log p(0 | x) - log p(1 | x), the log-odds of component 0, which orders the
## sequences as the posterior of component 0 does; the posterior itself rounds to
## exactly 1 for every sequence much more likely under component 0 (about a third
## of KaiB's), and those ties would come out in MSA order
log_odds_0 = log_p0 - log_p1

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


def process_cont_pred(cont_pred):
    cont_pred = cont_pred.copy()
    for i in range(cont_pred.shape[0]):
        for j in range(cont_pred.shape[1]):
            if abs(i - j) <= 6 or j <= i:
                cont_pred[i, j] = -np.inf
    thresh = np.sort(cont_pred.reshape(-1))[-L]
    return cont_pred >= thresh


def build_msa_subset(n, from_top=True):
    if from_top:
        seqs = [query_seq] + msa[: n - 1]
        names = ["query"] + ids[: n - 1].tolist()
    else:
        seqs = [query_seq] + msa[-(n - 1) :]
        names = ["query"] + ids[-(n - 1) :].tolist()
    subset = [(names[i], seqs[i]) for i in range(len(seqs))]
    return greedy_select(subset, 128, mode="max")


def build_msa_random(n):
    rng = np.random.default_rng(765456788)
    idx = rng.choice(len(msa), min(n - 1, len(msa)), replace=False)
    subset = [("query", query_seq)] + [(ids[i], msa[i]) for i in idx]
    return greedy_select(subset, 128, mode="max")


# ── Load MSA Transformer ──────────────────────────────────────────────────────
msa_transformer, msa_transformer_alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
## check if GPU is available and move the model to GPU if it is
if torch.cuda.is_available():
    msa_transformer = msa_transformer.eval().cuda()
else:
    msa_transformer = msa_transformer.eval()
msa_transformer_batch_converter = msa_transformer_alphabet.get_batch_converter()

# ── Load reference structures ─────────────────────────────────────────────────
with open("./script/conf.yaml") as f:
    config = yaml.safe_load(f)

state_label = {"2qke": "GS", "5jyt": "FS"}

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

## upper triangle only, and skip pairs close in sequence
mask = np.zeros((L, L), dtype=bool)
for i in range(L):
    for j in range(L):
        mask[i, j] = (abs(i - j) > 6) and (j > i)

cont_ref0 = (dist_ref0 <= CONTACT_CUTOFF) & mask
cont_ref1 = (dist_ref1 <= CONTACT_CUTOFF) & mask

## the three categories, a partition of each state's reference contacts: a pair is
## shared, specific to state 0, or specific to state 1. a residue unresolved in the
## other structure has dist = inf there and so counts as not in contact.
cont_shared = cont_ref0 & cont_ref1
cont_uniq_0 = cont_ref0 & ~cont_ref1
cont_uniq_1 = cont_ref1 & ~cont_ref0

print(
    f"{state_label[pdb_id_0.lower()]}: {cont_ref0.sum()} contacts, "
    f"{cont_uniq_0.sum()} state-specific",
    flush=True,
)
print(
    f"{state_label[pdb_id_1.lower()]}: {cont_ref1.sum()} contacts, "
    f"{cont_uniq_1.sum()} state-specific",
    flush=True,
)
print(f"shared by both states: {cont_shared.sum()}", flush=True)

cont_ref0 = cont_ref0[positions_kept][:, positions_kept]
cont_ref1 = cont_ref1[positions_kept][:, positions_kept]
cont_shared = cont_shared[positions_kept][:, positions_kept]
cont_uniq_0 = cont_uniq_0[positions_kept][:, positions_kept]
cont_uniq_1 = cont_uniq_1[positions_kept][:, positions_kept]

ticks = np.arange(0, L + 1, 20)

## initial sizes of the MSA slices, sorted by log-odds, in the first two rows
N_init_small = 32
N_init_large = 1024

fig, axes = plt.subplots(
    3, 4, figsize=(28, 18), gridspec_kw={"wspace": 0.35, "hspace": 0.4}
)
row_small, row_large, row_random = axes

msa0_small = build_msa_subset(N_init_small, from_top=True)
msa1_small = build_msa_subset(N_init_small, from_top=False)
cont_pred_0_small = process_cont_pred(predict_contacts(msa0_small))
cont_pred_1_small = process_cont_pred(predict_contacts(msa1_small))

msa0_large = build_msa_subset(N_init_large, from_top=True)
msa1_large = build_msa_subset(N_init_large, from_top=False)
cont_pred_0_large = process_cont_pred(predict_contacts(msa0_large))
cont_pred_1_large = process_cont_pred(predict_contacts(msa1_large))

msa_r_small = build_msa_random(N_init_small)
msa_r_large = build_msa_random(N_init_large)
cont_pred_r_small = process_cont_pred(predict_contacts(msa_r_small))
cont_pred_r_large = process_cont_pred(predict_contacts(msa_r_large))


def plot_contact_map(
    ax, cont_ref, cont_uniq, cont_pred, pdb_label, pred_label, color, marker="o"
):
    """Shared contacts as a gray backdrop, state-specific contacts in full color.

    Together the two layers are the complete reference contact map of this state, since
    shared and state-specific partition it exactly. ``cont_ref`` is still needed for the
    precision annotation, which is scored against that same full map.
    """
    rows, cols = np.where(cont_shared)
    ax.plot(rows, cols, marker, alpha=0.5, markersize=6, color="0.5", label="Shared")

    rows, cols = np.where(cont_uniq)
    ax.plot(
        rows,
        cols,
        marker,
        alpha=0.7,
        markersize=6,
        label=f"{state_label[pdb_label]} only",
        color=color,
    )
    rows, cols = np.where(cont_pred)
    ax.plot(rows, cols, "+", markersize=5, label=pred_label, color="black")
    ax.set_xlim(0, L + 1)
    ax.set_ylim(0, L + 1)
    ax.plot([0, L + 1], [0, L + 1], "k-", linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Residue index")
    ax.set_ylabel("Residue index")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    prec = cont_ref[cont_pred].mean()
    ax.text(
        0.97,
        0.03,
        f"Precision = {prec:.2f}",
        transform=ax.transAxes,
        fontsize=20,
        ha="right",
        va="bottom",
    )
    ax.legend(
        loc="lower right", bbox_to_anchor=(1.0, 0.10), markerscale=2, fontsize=12.5
    )


# columns: J0 vs ref0 | J0 vs ref1 | J1 vs ref0 | J1 vs ref1
plot_specs = [
    (cont_ref0, cont_uniq_0, "tab:blue", "o", pdb_id_0.lower(), "Cluster 0"),
    (cont_ref1, cont_uniq_1, "tab:orange", "s", pdb_id_1.lower(), "Cluster 0"),
    (cont_ref0, cont_uniq_0, "tab:blue", "o", pdb_id_0.lower(), "Cluster 1"),
    (cont_ref1, cont_uniq_1, "tab:orange", "s", pdb_id_1.lower(), "Cluster 1"),
]
preds_small = [
    cont_pred_0_small,
    cont_pred_0_small,
    cont_pred_1_small,
    cont_pred_1_small,
]
preds_large = [
    cont_pred_0_large,
    cont_pred_0_large,
    cont_pred_1_large,
    cont_pred_1_large,
]
preds_random = [
    cont_pred_r_small,
    cont_pred_r_small,
    cont_pred_r_large,
    cont_pred_r_large,
]
random_plot_specs = [
    (cont_ref0, cont_uniq_0, "tab:blue", "o", pdb_id_0.lower(), "Random"),
    (cont_ref1, cont_uniq_1, "tab:orange", "s", pdb_id_1.lower(), "Random"),
    (cont_ref0, cont_uniq_0, "tab:blue", "o", pdb_id_0.lower(), "Random"),
    (cont_ref1, cont_uniq_1, "tab:orange", "s", pdb_id_1.lower(), "Random"),
]

for ax, pred, (cont_ref, cont_uniq, color, marker, pdb_label, pred_label) in zip(
    row_small, preds_small, plot_specs
):
    plot_contact_map(
        ax, cont_ref, cont_uniq, pred, pdb_label, pred_label, color, marker=marker
    )

for ax, pred, (cont_ref, cont_uniq, color, marker, pdb_label, pred_label) in zip(
    row_large, preds_large, plot_specs
):
    plot_contact_map(
        ax, cont_ref, cont_uniq, pred, pdb_label, pred_label, color, marker=marker
    )

for ax, pred, (cont_ref, cont_uniq, color, marker, pdb_label, pred_label) in zip(
    row_random, preds_random, random_plot_specs
):
    plot_contact_map(
        ax, cont_ref, cont_uniq, pred, pdb_label, pred_label, color, marker=marker
    )

## the precisions on the figure, against each state's full contact map, so that
## runs can be compared without reading the figures
precisions = {}
for size, preds in (
    ("small", (cont_pred_0_small, cont_pred_1_small, cont_pred_r_small)),
    ("large", (cont_pred_0_large, cont_pred_1_large, cont_pred_r_large)),
):
    for slice_name, pred in zip(("cluster_0", "cluster_1", "random"), preds):
        precisions[f"{slice_name}_{size}"] = {
            state_label[pdb_id_0.lower()]: float(cont_ref0[pred].mean()),
            state_label[pdb_id_1.lower()]: float(cont_ref1[pred].mean()),
        }
with open(
    f"./output/{dir_name}/seed_{random_seed}/msa_transformer{out_suffix}_precision.yaml",
    "w",
) as f:
    yaml.safe_dump(precisions, f)

plt.savefig(
    f"./output/{dir_name}/seed_{random_seed}/msa_transformer{out_suffix}.png",
    dpi=300,
    bbox_inches="tight",
)
plt.savefig(
    f"./output/{dir_name}/seed_{random_seed}/msa_transformer{out_suffix}.pdf",
    dpi=300,
    bbox_inches="tight",
)

plt.savefig(
    f"./output/{dir_name}/seed_{random_seed}/msa_transformer{out_suffix}.eps",
    bbox_inches="tight",
)
