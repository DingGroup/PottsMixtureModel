"""Plot the PottsMix model of RfaH with state-specific reference contacts highlighted.

The figure is a 2x3 grid. The left column has the log-likelihood and the trace of the
mixture weight alpha_0. The other two columns are contact maps, one row per reference
structure (structure 0 on top, structure 1 below) and one column per mixture
component (J_0 in the middle, J_1 on the right): J_0 vs structure 0, J_1 vs
structure 0, J_0 vs structure 1, and J_1 vs structure 1. Components are not matched
to states here; which component captures which fold is judged downstream, from the
AlphaFold2 and MSA Transformer predictions of the sub-MSAs enriched in each.
In every contact map the reference contacts are split into

  * contacts shared by both reference structures -> light gray, desaturated
  * contacts specific to the state shown in that panel -> full color, larger

so that the only saturated marks on a panel are the state-specific contacts and the
predicted couplings. The question a panel answers -- do the predicted contacts of the
component land on the contacts that distinguish this state? -- becomes a direct visual
overlap check.

A single ``CONTACT_CUTOFF`` decides contacts in both structures, so every reference
contact falls into exactly one of three categories: specific to state 0, specific to
state 1, or shared. State-specific is a plain set difference -- in contact here, not in
contact in the other state -- which means each panel draws its complete reference contact
map, split into the gray shared part and the colored state-specific part.

A residue that one structure does not resolve counts as not in contact there, so a pair
resolved in only one state comes out state-specific. That is intentional: a disordered
residue is not forming a stable contact. It matters twice for RfaH -- 2LCL does not
resolve the NTD (the CTD is released in the active state, which is what makes the
autoinhibited NTD-CTD interface the clearest fold-distinguishing signal), and 5OND does
not resolve the 98-117 linker or the 156-162 tail.

RfaH only refolds in its CTD; the NTD is the same fold in both states. That is imposed
here by copying the NTD block of the ref1 *distances* into ref0 before any thresholding,
so the NTD comes out as shared rather than fold-distinguishing, and the state-specific
split stays consistent with the override. As a result every highlighted contact falls
in the CTD.

RfaH-specific constants (the top-L/3 contact cutoff, the 30-residue axis ticks) are
hard-coded rather than branched on ``name``. The figure is written to
``output/<run>/seed_<seed>/model_highlight.{pdf,eps,png}``.
"""

import argparse
import os
import pickle

import gemmi
import matplotlib.pyplot as plt
import numpy as np
import yaml
from run_options import MIXTURE

## shared style file at examples/presentation.mplstyle
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)

parser = argparse.ArgumentParser(
    description="Plot the RfaH PottsMix model with state-specific contacts highlighted"
)
parser.add_argument(
    "--name",
    type=str,
    choices=["rfah"],
    help="name of the protein family (this script only supports rfah)",
    required=True,
)
parser.add_argument(
    "--seed",
    type=int,
    help="random seed of the PottsMix run; default: best seed by validation log-likelihood",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()


name = args.name
lr = args.lr
seed = args.seed
T_init = args.T_init
anneal_steps = args.anneal_steps

## CB-CB distance (in Angstrom) below which a residue pair counts as in contact; the
## same threshold decides contacts in both reference structures, so a contact is
## state-specific exactly when it is present in one map and absent from the other
CONTACT_CUTOFF = 10.0

## RfaH refolds only in the CTD; residues before this index are the shared NTD
NTD_END = 97

print("=" * 80, flush=True)
print(f"Protein family: {name}", flush=True)
print(f"Learning rate: {lr}", flush=True)
print(f"Random seed: {seed}", flush=True)
print(f"Initial temperature: {T_init}", flush=True)
print(f"Annealing steps: {anneal_steps}", flush=True)
print(f"Contact cutoff: {CONTACT_CUTOFF} A", flush=True)
print("=" * 80, flush=True)

dir_name = MIXTURE.dir_name(args)

## default to the best seed by validation log-likelihood, selected by
## 04_evaluate_pottsmix.py
if seed is None:
    with open(f"./output/{dir_name}/best_seed_and_step.yaml") as f:
        seed = int(yaml.safe_load(f)["best_seed"])

with open(f"./output/{dir_name}/ll_logs.pkl", "rb") as f:
    ll_logs = pickle.load(f)
    ll_train_log = ll_logs["ll_train_log"][seed]
    ll_val_log = ll_logs["ll_val_log"][seed]
    alphas_log = ll_logs["alphas_log"][seed]

fig, axes = plt.subplots(
    2, 3, figsize=(15, 10), gridspec_kw={"wspace": 0.3, "hspace": 0.3}
)
ax_ll, ax_alpha = axes[:, 0]
## contact maps: axes[s, 1 + r] is component r against reference structure s
ax_maps = axes[:, 1:]


ax_ll.plot(ll_train_log, label="Train", color="tab:gray", alpha=0.8)
ax_ll.plot(ll_val_log, label="Validation", color="black", alpha=0.8)
ax_ll.set_xlabel("Number of steps")
ax_ll.set_ylabel("Log-likelihood")
ax_ll.axvline(
    np.argmax(ll_val_log), color="black", linestyle="--", linewidth=1, alpha=0.6
)
ax_ll.legend()

ax_alpha.plot(alphas_log[:, 0], color="black")

ax_alpha.set_ylim(-0.1, 1.1)
ax_alpha.set_xlabel("Number of steps")
ax_alpha.set_ylabel(r"Estimated $\alpha_0$")
ax_alpha.axvline(
    np.argmax(ll_val_log), color="black", linestyle="--", linewidth=1, alpha=0.6
)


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


def load_cb_distances(pdb_id, L):
    """CB-CB distance matrix in full sequence coordinates; inf where unresolved."""
    structure = gemmi.read_structure(f"./data/{pdb_id}.cif")
    residues = [res for res in structure[0][0].get_polymer()]
    dist = np.ones((L, L)) * np.inf
    for i, res1 in enumerate(residues):
        for j, res2 in enumerate(residues):
            if i != j:
                dist[res1.seqid.num - 1, res2.seqid.num - 1] = compute_cb_distance(
                    res1, res2
                )
    return dist


with open("./script/conf.yaml", "r") as f:
    config = yaml.safe_load(f)

query_seq = config["query_seq"][name]
L = len(query_seq)
pdb_id_0 = config["ref_structure"][name]["ref0"]["pdb_id"]
pdb_id_1 = config["ref_structure"][name]["ref1"]["pdb_id"]

state_label = {"2lcl": "Active", "5ond": "Autoinhibited"}
label_0 = state_label[pdb_id_0.lower()]
label_1 = state_label[pdb_id_1.lower()]

dist_ref0 = load_cb_distances(pdb_id_0, L)
dist_ref1 = load_cb_distances(pdb_id_1, L)

## the NTD has the same fold in both states; overriding the distances (rather than the
## contacts) keeps the shared / state-specific split below consistent with it
dist_ref0[0:NTD_END, 0:NTD_END] = dist_ref1[0:NTD_END, 0:NTD_END]

## upper triangle only, and skip pairs close in sequence
mask = np.zeros((L, L), dtype=bool)
for i in range(L):
    for j in range(L):
        mask[i, j] = (abs(i - j) > 6) and (j > i)

cont_ref0 = (dist_ref0 <= CONTACT_CUTOFF) & mask
cont_ref1 = (dist_ref1 <= CONTACT_CUTOFF) & mask

cont_shared = cont_ref0 & cont_ref1
## state-specific: in contact here, not in contact in the other state.
##
## a residue unresolved in the other structure has dist = inf there, so it lands in
## "not in contact" -- deliberately. a residue that is disordered in one state is not
## forming a stable contact in it, so a contact seen only in the other state is
## genuinely state-specific. this covers two distinct cases for RfaH: 2LCL not
## resolving the NTD at all (the CTD is released in the active state), and 5OND not
## resolving the 98-117 linker or the 156-162 tail.
cont_uniq_0 = cont_ref0 & ~cont_ref1
cont_uniq_1 = cont_ref1 & ~cont_ref0

## reported below only to show how much of the autoinhibited-specific set is the
## NTD-CTD interface; it does not enter the classification
ntd = np.zeros(L, dtype=bool)
ntd[0:NTD_END] = True
interdomain = np.outer(ntd, ~ntd) | np.outer(~ntd, ntd)

print(
    f"{label_0}: {cont_ref0.sum()} contacts, {cont_uniq_0.sum()} state-specific",
    flush=True,
)
print(
    f"{label_1}: {cont_ref1.sum()} contacts, {cont_uniq_1.sum()} state-specific "
    f"({(cont_uniq_1 & interdomain).sum()} of them across the NTD-CTD interface)",
    flush=True,
)
print(f"shared by both states: {cont_shared.sum()}", flush=True)

best_step = int(np.argmax(ll_val_log))
with open(f"./output/{dir_name}/seed_{seed}/models/step_{best_step}.pkl", "rb") as f:
    data = pickle.load(f)

with open("./output/msa.pkl", "rb") as f:
    positions_kept = pickle.load(f)["positions_kept"]


def predict_contacts_full(J):
    """Top predicted contacts of one component, in full sequence coordinates."""
    cont_pred = compute_interaction_scores(J)
    cont_pred_full = np.zeros((L, L), dtype=bool)
    for idx_i, pos_i in enumerate(positions_kept):
        for idx_j, pos_j in enumerate(positions_kept):
            cont_pred_full[pos_i, pos_j] = cont_pred[idx_i, idx_j]
    return cont_pred_full


## predicted contacts of each raw component (as trained)
cont_pred_raw = [
    predict_contacts_full(np.array(data["params"]["J"][r])) for r in [0, 1]
]

## for reference: precision of each component's top predicted contacts on the
## contacts specific to each state
precision = np.zeros((2, 2))  ## [raw component, state]
for r in [0, 1]:
    n_pred = cont_pred_raw[r].sum()
    hits = [(cont_pred_raw[r] & c).sum() for c in [cont_uniq_0, cont_uniq_1]]
    precision[r] = np.array(hits) / n_pred
    print(
        f"component {r}: "
        f"top {n_pred} predicted contacts, precision on {label_0}-specific "
        f"{hits[0]}/{n_pred} = {precision[r, 0]:.3f}, on {label_1}-specific "
        f"{hits[1]}/{n_pred} = {precision[r, 1]:.3f}",
        flush=True,
    )


def plot_contact_panel(
    ax, cont_uniq, cont_pred_full, marker, color, label, pred_label, title=None
):
    """Shared contacts as a gray backdrop, state-specific contacts in full color.

    Together the two layers are the complete reference contact map of this state, since
    shared and state-specific partition it exactly.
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
        color=color,
        label=f"{label} only",
    )

    rows, cols = np.where(cont_pred_full)
    ax.plot(rows, cols, "+", markersize=5, label=pred_label, color="black")

    ax.set_xlim(-1, L + 3)
    ax.set_ylim(-1, L + 3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Residue index")
    ax.set_ylabel("Residue index")
    ## only the upper triangle carries data, so the lower-right corner is always free.
    ## the font is below the default size because "Autoinhibited only" is a long
    ## label and the default size makes the box wide enough to cover data
    ax.legend(markerscale=1.5, loc="lower right", framealpha=0.9, fontsize=12.5)
    ax.grid(True, linestyle="--", alpha=0.5)
    ## add diagonal line for reference
    ax.plot([-1, L + 3], [0, L + 3], "k-", linewidth=0.6)
    if title is not None:
        ax.set_title(title)


## one row per reference structure (state 0 on top, state 1 below) and one column per
## component (J_0 in the middle, J_1 on the right)
cont_uniq = [cont_uniq_0, cont_uniq_1]
state_labels = [label_0, label_1]
state_styles = [("o", "tab:blue"), ("s", "tab:orange")]
for state in [0, 1]:
    marker, color = state_styles[state]
    for r in [0, 1]:
        plot_contact_panel(
            ax_maps[state, r],
            cont_uniq[state],
            cont_pred_raw[r],
            marker,
            color,
            state_labels[state],
            rf"$J_{r}$",
            title=rf"$J_{r}$ vs {state_labels[state]}",
        )

ticks = np.arange(0, L + 1, 30)  ## rfah
for ax in ax_maps.flat:
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)


out_prefix = f"./output/{dir_name}/seed_{seed}/model_highlight"
plt.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
plt.savefig(f"{out_prefix}.eps", bbox_inches="tight")
plt.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
print(f"Saved figure to {out_prefix}.png", flush=True)
