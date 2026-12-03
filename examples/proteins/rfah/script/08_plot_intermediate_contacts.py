"""Contacts of the RfaH intermediate state vs the PottsMix and MSA Transformer
predictions.

The references are the two models of the intermediate state, two folds of the CTD,
``data/intermediate_state_1.pdb`` and ``intermediate_state_2.pdb``, each with its own
pair of columns. Each is compared with the top predicted contacts of the couplings of
each PottsMix component (in the raw component order of the model) and with the MSA
Transformer contacts predicted from the MSA slices, sorted by the log-odds of
component 0, enriched in each component.

Writes ``intermediate_state.*`` and a poster-sized ``intermediate_state_big.*``.
"""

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

parser = argparse.ArgumentParser(
    description=(
        "Compare the contacts of the RfaH intermediate state with the PottsMix and "
        "MSA Transformer predictions"
    )
)
parser.add_argument(
    "--seed",
    type=int,
    help="random seed of the PottsMix run; default: best seed by validation log-likelihood",
)
parser.add_argument(
    "--panel_size",
    type=float,
    default=12.0,
    help=(
        "side length in inches of one panel in the large figure. 12 puts ~5 pt on a "
        "residue, enough to separate neighbouring pairs against the per-residue grid"
    ),
)
parser.add_argument(
    "--tick_step",
    type=int,
    default=20,
    help="spacing in residues between labelled axis ticks in the large figure",
)
parser.add_argument(
    "--dpi",
    type=int,
    default=150,
    help="resolution of the large figure's PNG; it is poster-sized, so 150 suffices",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()


name = "rfah"
lr = args.lr
seed = args.seed
T_init = args.T_init
anneal_steps = args.anneal_steps

print("=" * 80, flush=True)
print(f"Protein family: {name}", flush=True)
print(f"Learning rate: {lr}", flush=True)
print(f"Random seed: {seed}", flush=True)
print(f"Initial temperature: {T_init}", flush=True)
print(f"Annealing steps: {anneal_steps}", flush=True)
print("=" * 80, flush=True)

dir_name = MIXTURE.dir_name(args)

## default to the best seed by validation log-likelihood, selected by
## 04_evaluate_pottsmix.py
if seed is None:
    with open(f"./output/{dir_name}/best_seed_and_step.yaml") as f:
        seed = int(yaml.safe_load(f)["best_seed"])


## Contact map
def compute_cb_distance(res1, res2):
    ## Compute the distance between C-beta atoms of two residues (or C-alpha for glycine)
    def get_cb_atom(res):
        for atom in res:
            if atom.name == "CB":
                return atom
        # If CB is not present (e.g., for glycine), use CA
        for atom in res:
            if atom.name == "CA":
                return atom
        raise ValueError(f"No CB or CA atom found in residue {res.seqid}")

    cb1 = get_cb_atom(res1)
    cb2 = get_cb_atom(res2)
    return cb1.pos.dist(cb2.pos)


def compute_interaction_scores(J):
    L = J.shape[-1]
    score_FN = np.zeros([L, L])
    for i in range(L):
        for j in range(i + 1, L):
            J_prime = J[1:, 1:, i, j]
            J_prime = (
                J_prime
                - J_prime.mean(0).reshape([1, -1])
                - J_prime.mean(1).reshape([-1, 1])
                + J_prime.mean()
            )
            score_FN[i, j] = np.sqrt(np.sum(J_prime * J_prime))
            score_FN[j, i] = score_FN[i, j]
    score_CN = score_FN - score_FN.mean(1).reshape([-1, 1]).dot(
        score_FN.mean(0).reshape([1, -1])
    ) / np.mean(score_FN)
    for i in range(score_CN.shape[0]):
        for j in range(score_CN.shape[1]):
            if abs(i - j) <= 6:
                score_CN[i, j] = -np.inf
            if j <= i:
                score_CN[i, j] = -np.inf
    tmp = np.copy(score_CN).reshape([-1])
    tmp.sort()
    cutoff = tmp[-(L // 3)]  ## rfah: keep the top L/3 pairs
    contact = score_CN >= cutoff
    return contact


with open("./script/conf.yaml", "r") as f:
    config = yaml.safe_load(f)

query_seq = config["query_seq"][name]
L = len(query_seq)


## references: the two models of the intermediate state, two folds of the CTD; each
## gets its own pair of columns, couplings and MSA Transformer, in the figures
REFERENCES = ["intermediate_state_1", "intermediate_state_2"]


def intermediate_contacts(name):
    """Contacts of a model of the intermediate state: CB-CB within 10 A, j > i + 6."""
    structure = gemmi.read_structure(f"./data/{name}.pdb")
    residues = [res for res in structure[0][0].get_polymer()]
    dist = np.ones((L, L)) * np.inf
    for i, res1 in enumerate(residues):
        for j, res2 in enumerate(residues):
            if i != j:
                dist[res1.seqid.num - 1, res2.seqid.num - 1] = compute_cb_distance(
                    res1, res2
                )
    cont = dist <= 10
    for i in range(L):
        for j in range(L):
            if abs(i - j) <= 6 or j <= i:
                cont[i, j] = False
    return cont


cont_refs = [intermediate_contacts(name) for name in REFERENCES]


# ── Load model ────────────────────────────────────────────────────────────────
with open(f"./output/{dir_name}/seed_{seed}/best_step.yaml") as f:
    best_step = yaml.safe_load(f)["best_step"]

with open(f"./output/{dir_name}/seed_{seed}/models/step_{best_step}.pkl", "rb") as f:
    data = pickle.load(f)
    alpha0, alpha1 = data["alphas"][0], data["alphas"][1]
    params = data["params"]
    ## Fs holds the free energies of every step so far; this step's are the last two
    Fs = data["Fs"][-2:]

J0 = np.array(data["params"]["J"][0])
J1 = np.array(data["params"]["J"][1])


cont_pred_0 = compute_interaction_scores(J0)
cont_pred_1 = compute_interaction_scores(J1)

ticks = np.arange(0, L + 1, 30)


## components 0 and 1, in the raw component order of the model
param0 = jtu.tree_map(lambda x: x[0], params)
param1 = jtu.tree_map(lambda x: x[1], params)
F0, F1 = Fs[0], Fs[1]

with open("./output/msa.pkl", "rb") as f:
    msa_data = pickle.load(f)
    msa = msa_data["msa"]
    ids = np.array(msa_data["ids"])

# ── Rank the MSA by the log-odds of component 0 ──────────────────────────────────────────
u0 = compute_energy(msa, param0, batch_size=128)
u1 = compute_energy(msa, param1, batch_size=128)

x_data = u0 - F0
y_data = u1 - F1

log_p0 = np.log(alpha0) - np.array(x_data)
log_p1 = np.log(alpha1) - np.array(y_data)
## sort by log p(0 | x) - log p(1 | x), the log-odds of component 0, which orders the
## sequences as the posterior of component 0 does; the posterior itself rounds to
## exactly 1 for every sequence much more likely under component 0, and those ties
## would come out in MSA order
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


# ── Load MSA Transformer ──────────────────────────────────────────────────────
msa_transformer, msa_transformer_alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
## check if GPU is available and move the model to GPU if it is
if torch.cuda.is_available():
    msa_transformer = msa_transformer.eval().cuda()
else:
    msa_transformer = msa_transformer.eval()
msa_transformer_batch_converter = msa_transformer_alphabet.get_batch_converter()

## each component's slice: the query and the 2^4 - 1 sequences most like it, within
## the 128 sequences build_msa_subset passes to the MSA Transformer
N_init_small = 2**4

msa0_small = build_msa_subset(N_init_small, from_top=True)
msa1_small = build_msa_subset(N_init_small, from_top=False)
cont_pred_0_small = process_cont_pred(predict_contacts(msa0_small))
cont_pred_1_small = process_cont_pred(predict_contacts(msa1_small))


def plot_coupling_map(ax, cont_ref, cont_pred, pred_label, marker, alpha):
    """The reference contacts and a component's top coupling contacts."""
    rows, cols = np.where(cont_ref)
    ax.plot(rows, cols, marker, alpha=alpha, markersize=5, color="tab:green")
    rows, cols = np.where(cont_pred)
    ax.plot(rows, cols, "+", markersize=5, label=pred_label, color="black")
    ax.set_xlim(-1, L + 3)
    ax.set_ylim(-1, L + 3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Residue index")
    ax.set_ylabel("Residue index")
    ax.legend(markerscale=2)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.plot([-1, L + 3], [-1, L + 3], "k-", linewidth=0.6)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)


def plot_contact_map(ax, cont_ref, cont_pred, pred_label, color, marker="^"):
    """The reference contacts and the MSA Transformer contacts, with the precision."""
    rows, cols = np.where(cont_ref)
    ax.plot(
        rows,
        cols,
        marker,
        alpha=0.5,
        markersize=5,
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
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.10), markerscale=2)


## rows = mixture component; columns = couplings | MSA Transformer, once per reference
fig, axes = plt.subplots(
    2,
    2 * len(REFERENCES),
    figsize=(10 * len(REFERENCES), 10),
    gridspec_kw={"wspace": 0.3, "hspace": 0.3},
)
for k, (name_ref, cont_ref) in enumerate(zip(REFERENCES, cont_refs)):
    ax_c0, ax_c1 = axes[:, 2 * k]
    ax_msat0, ax_msat1 = axes[:, 2 * k + 1]
    plot_coupling_map(ax_c0, cont_ref, cont_pred_0, r"$J_0$", "o", 0.3)
    plot_coupling_map(ax_c1, cont_ref, cont_pred_1, r"$J_1$", "s", 0.5)
    plot_contact_map(ax_msat0, cont_ref, cont_pred_0_small, "MSA Transformer", "green")
    plot_contact_map(ax_msat1, cont_ref, cont_pred_1_small, "MSA Transformer", "green")
    ax_c0.set_title(f"vs {name_ref}", fontsize=14)
    ax_msat0.set_title(f"vs {name_ref}", fontsize=14)

plt.savefig(f"./output/{dir_name}/seed_{seed}/intermediate_state.pdf")
plt.savefig(f"./output/{dir_name}/seed_{seed}/intermediate_state.eps")
plt.savefig(f"./output/{dir_name}/seed_{seed}/intermediate_state.png", dpi=300)
print(
    f"Saved figure to ./output/{dir_name}/seed_{seed}/intermediate_state.png",
    flush=True,
)


# ── Large figure: the same panels, sized so individual pairs are readable ────────
## A second rendering of exactly the same data as the figure above, at the resolution of
## 05_plot_contact_maps.py: each panel is --panel_size inches square, a faint grid line
## is drawn at *every* residue index with a labelled/heavier one every --tick_step, and
## the marker sizes come from the width of one residue in points, so a marker can be
## traced back to its exact (i, j) by counting cells from the nearest labelled tick.
##
## The drawing code below is separate from the functions above, which differ between
## themselves in axis padding, diagonal, legend placement and whether a precision
## annotation is drawn.

## has to fit a y axis label plus its tick labels between columns, and the panel titles
## between rows
GAP_IN = 1.7
MARGIN_IN = 1.4


def draw_big_panel(
    ax, cont_ref, ref_label, cont_pred, marker, pred_label, title, cell_pt
):
    """One contact-map panel: an intermediate-state reference plus one predicted set."""
    rows, cols = np.where(cont_ref)
    ax.plot(
        rows,
        cols,
        marker,
        alpha=0.5,
        markersize=0.85 * cell_pt,
        color="tab:green",
        label=ref_label,
        linestyle="none",
    )
    rows, cols = np.where(cont_pred)
    ax.plot(
        rows,
        cols,
        "+",
        markersize=0.8 * cell_pt,
        markeredgewidth=0.12 * cell_pt,
        color="black",
        label=pred_label,
        linestyle="none",
    )

    ax.set_xlim(-1, L + 3)
    ax.set_ylim(-1, L + 3)
    ax.plot([-1, L + 3], [-1, L + 3], "k-", linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Residue index")
    ax.set_ylabel("Residue index")
    ax.set_title(title)

    ## labelled ticks every --tick_step residues, an unlabelled tick at every residue
    ax.set_xticks(np.arange(0, L + 1, args.tick_step))
    ax.set_yticks(np.arange(0, L + 1, args.tick_step))
    ax.set_xticks(np.arange(0, L + 1, 1), minor=True)
    ax.set_yticks(np.arange(0, L + 1, 1), minor=True)
    ax.grid(True, which="major", linestyle="-", linewidth=0.9, alpha=0.55, color="0.4")
    ax.grid(True, which="minor", linestyle="-", linewidth=0.4, alpha=0.25, color="0.6")
    ax.tick_params(which="minor", length=2)
    ax.set_axisbelow(True)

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
    ## only the upper triangle carries data, so the lower-right corner is always free
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.10), framealpha=0.9)
    return prec


## rows = mixture component; columns = PottsMix couplings | MSA Transformer, once per
## reference
big_panels = [
    [
        panel
        for name_ref, cont_ref in zip(REFERENCES, cont_refs)
        for panel in (
            (
                cont_ref,
                name_ref,
                cont_pred_c,
                marker,
                rf"$J_{c}$",
                rf"Component {c}: Mix Potts $J_{c}$ vs {name_ref}",
            ),
            (
                cont_ref,
                name_ref,
                cont_pred_msat,
                "^",
                "MSA Transformer",
                f"Component {c}: MSA Transformer vs {name_ref}",
            ),
        )
    ]
    for c, cont_pred_c, cont_pred_msat, marker in (
        (0, cont_pred_0, cont_pred_0_small, "o"),
        (1, cont_pred_1, cont_pred_1_small, "s"),
    )
]

nrows, ncols = len(big_panels), len(big_panels[0])
panel = args.panel_size
fig_w = ncols * panel + (ncols - 1) * GAP_IN + 2 * MARGIN_IN
fig_h = nrows * panel + (nrows - 1) * GAP_IN + 2 * MARGIN_IN

## one residue occupies this many points on the axis; the +4 matches the padding the
## axis limits add beyond the drawn span
cell_pt = panel * 72.0 / (L + 4)

## sized so each panel comes out exactly --panel_size square rather than whatever is
## left over after matplotlib's default margins
fig_big, axes_big = plt.subplots(
    nrows,
    ncols,
    figsize=(fig_w, fig_h),
    gridspec_kw={
        "wspace": GAP_IN / panel,
        "hspace": GAP_IN / panel,
        "left": MARGIN_IN / fig_w,
        "right": 1.0 - MARGIN_IN / fig_w,
        "bottom": MARGIN_IN / fig_h,
        "top": 1.0 - MARGIN_IN / fig_h,
    },
)

print(
    f"\nlarge figure: {fig_w:.1f} x {fig_h:.1f} in, {panel:.1f} in panels, "
    f"{cell_pt:.1f} pt per residue",
    flush=True,
)
for row_axes, row_specs in zip(np.atleast_2d(axes_big), big_panels):
    for ax, (cont_ref, ref_label, cont_pred, marker, pred_label, title) in zip(
        row_axes, row_specs
    ):
        prec = draw_big_panel(
            ax, cont_ref, ref_label, cont_pred, marker, pred_label, title, cell_pt
        )
        print(f"  {title:<58s} precision {prec:.2f}", flush=True)

out_prefix = f"./output/{dir_name}/seed_{seed}/intermediate_state_big"
fig_big.savefig(f"{out_prefix}.png", dpi=args.dpi, bbox_inches="tight")
fig_big.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
plt.close(fig_big)
print(f"Saved figure to {out_prefix}.png", flush=True)
