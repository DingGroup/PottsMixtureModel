"""Plot diagnostics for a single (non-mixture) Potts model trained by ``03_train_potts.py``.

This is the single-state counterpart of ``05_plot_pottsmix.py``. It plots the run
of one seed (``--seed``, default 0) as a three-panel figure:

  1. train / validation log-likelihood vs. training step (relative to the step-0 model)
  2. predicted contacts overlaid on the reference contacts of state 0
  3. predicted contacts overlaid on the reference contacts of state 1

Because a single Potts model has only one coupling matrix, the same predicted
contact map is drawn in both panels: the point of the comparison is to show which
of the two reference states the single model captures (and which contacts it
mixes together).

A single ``CONTACT_CUTOFF`` decides contacts in both structures, so each reference
contact is either shared (drawn gray) or specific to that panel's state (drawn in
color). A residue that one structure does not resolve counts as not in contact there,
so a pair resolved in only one state comes out state-specific.

The log-likelihood curves are read from the per-step pickles written by
``03_train_potts.py`` (each stores the cumulative ``ll_train`` / ``ll_val``). Those
pickles also contain the parameters and samples, so scanning all of them is
expensive; the extracted curves are cached in ``ll_logs.pkl`` inside the seed
directory and reused unless ``--refresh`` is given.

The best step by validation log-likelihood is written to ``seed_<seed>/best_step.yaml``.

Only one seed is trained: the log-likelihood of a single Potts model is concave in
``h`` and ``J``, so every initialization reaches the same fitted distribution, and
other seeds would differ only by the noise of the Gibbs-sampled gradients.
"""

import argparse
import glob
import os
import pickle

import gemmi
import matplotlib.pyplot as plt
import numpy as np
import yaml
from run_options import POTTS

## shared style file at examples/presentation.mplstyle
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)

parser = argparse.ArgumentParser(
    description="Plot log-likelihood and contact maps for a trained Potts model"
)
parser.add_argument(
    "--name", type=str, help="name of the protein family", required=True
)
parser.add_argument(
    "--seed", type=int, default=0, help="random seed of the Potts model run"
)
parser.add_argument(
    "--refresh",
    action="store_true",
    help="re-read every step pickle instead of using the cached ll_logs.pkl",
)
POTTS.add_arguments(parser)
args = parser.parse_args()


name = args.name
lr = args.lr
seed = args.seed

## CB-CB distance (in Angstrom) below which a residue pair counts as in contact; the
## same threshold decides contacts in both reference structures, so a contact is
## state-specific exactly when it is present in one map and absent from the other
CONTACT_CUTOFF = 10.0

print("=" * 80, flush=True)
print(f"Protein family: {name}", flush=True)
print(f"Learning rate: {lr}", flush=True)
print(f"Random seed: {seed}", flush=True)
print("=" * 80, flush=True)

dir_name = POTTS.dir_name(args)
run_dir = f"./output/{dir_name}"


## ---------------------------------------------------------------------------
## Log-likelihood curves
## ---------------------------------------------------------------------------
def find_num_steps(seed):
    """Largest N such that step_0.pkl ... step_N.pkl all exist."""
    steps = set()
    for path in glob.glob(f"{run_dir}/seed_{seed}/models/step_*.pkl"):
        steps.add(int(os.path.basename(path)[len("step_") : -len(".pkl")]))
    num_steps = 0
    while num_steps + 1 in steps:
        num_steps += 1
    return num_steps


def read_ll_log(seed):
    """Collect the cumulative train/validation log-likelihood at every step.

    ``03_train_potts.py`` does not store the log-likelihood of the step-0 model, but it
    is recovered from step 1 as ``ll - delta_ll``.
    """
    num_steps = find_num_steps(seed)
    ll_train, ll_val = [], []
    for step in range(1, num_steps + 1):
        with open(f"{run_dir}/seed_{seed}/models/step_{step}.pkl", "rb") as f:
            data = pickle.load(f)
        ll_train.append(data["ll_train"])
        ll_val.append(data["ll_val"])
        if step == 1:
            ll_train.insert(0, data["ll_train"] - data["delta_ll_train"])
            ll_val.insert(0, data["ll_val"] - data["delta_ll_val"])
        print(
            f"seed {seed}, step {step}/{num_steps}: "
            f"ll_train = {ll_train[-1]:.4f}, ll_val = {ll_val[-1]:.4f}",
            flush=True,
        )
    return np.array(ll_train), np.array(ll_val)


def load_ll_log(seed):
    """Return the (train, validation) curves for ``seed``, using the per-seed cache."""
    ll_logs_file = f"{run_dir}/seed_{seed}/ll_logs.pkl"
    if os.path.exists(ll_logs_file) and not args.refresh:
        with open(ll_logs_file, "rb") as f:
            ll_logs = pickle.load(f)
        return ll_logs["ll_train_log"], ll_logs["ll_val_log"]

    print(
        f"Reading step pickles for seed {seed} (this reads several GB) ...", flush=True
    )
    ll_train_log, ll_val_log = read_ll_log(seed)
    with open(ll_logs_file, "wb") as f:
        pickle.dump({"ll_train_log": ll_train_log, "ll_val_log": ll_val_log}, f)
    return ll_train_log, ll_val_log


ll_train_log, ll_val_log = load_ll_log(seed)

## log-likelihoods are only defined up to the free energy of the reference (step-0)
## model, so report them relative to step 0
ll_train_log = ll_train_log - ll_train_log[0]
ll_val_log = ll_val_log - ll_val_log[0]

best_step = int(np.argmax(ll_val_log))
print(
    f"Best step: {best_step}, "
    f"ll_val = {ll_val_log[best_step]:.4f}, "
    f"ll_train = {ll_train_log[best_step]:.4f}",
    flush=True,
)

seed_dir = f"{run_dir}/seed_{seed}"
## the log-likelihoods stored here are relative to the step-0 model
best_step_file = f"{seed_dir}/best_step.yaml"
with open(best_step_file, "w") as f:
    yaml.dump(
        {
            "best_step": best_step,
            "ll_train": float(ll_train_log[best_step]),
            "ll_val": float(ll_val_log[best_step]),
        },
        f,
        sort_keys=False,
    )
print(f"Saved best seed/step summary to {best_step_file}", flush=True)


## ---------------------------------------------------------------------------
## Contact map
## ---------------------------------------------------------------------------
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
    if name == "kaib":
        cutoff = tmp[-(L // 2)]
    elif name == "rfah":
        cutoff = tmp[-(L // 3)]
    else:
        raise ValueError(f"No contact-map cutoff defined for protein family {name}")
    contact = score_CN >= cutoff
    return contact


with open("./script/conf.yaml", "r") as f:
    config = yaml.safe_load(f)

query_seq = config["query_seq"][name]
L = len(query_seq)
pdb_id_0 = config["ref_structure"][name]["ref0"]["pdb_id"]
pdb_id_1 = config["ref_structure"][name]["ref1"]["pdb_id"]

state_label = {
    "2qke": "GS",
    "5jyt": "FS",
    "2lcl": "Active",
    "5ond": "Autoinhibited",
}


structure = gemmi.read_structure(f"./data/{pdb_id_0}.cif")
chain = structure[0][0]
residues = [res for res in chain.get_polymer()]
dist_ref0 = np.ones((L, L)) * np.inf
for i, res1 in enumerate(residues):
    for j, res2 in enumerate(residues):
        if i != j:
            d = compute_cb_distance(res1, res2)
            dist_ref0[res1.seqid.num - 1, res2.seqid.num - 1] = d

structure = gemmi.read_structure(f"./data/{pdb_id_1}.cif")
residues = [res for res in structure[0][0].get_polymer()]
dist_ref1 = np.ones((L, L)) * np.inf
for i, res1 in enumerate(residues):
    for j, res2 in enumerate(residues):
        if i != j:
            d = compute_cb_distance(res1, res2)
            dist_ref1[res1.seqid.num - 1, res2.seqid.num - 1] = d

## the NTD of rfah has the same fold in both states; overriding the distances (rather
## than the contacts) keeps the shared / state-specific split below consistent with it
if name == "rfah":
    dist_ref0[0:97, 0:97] = dist_ref1[0:97, 0:97]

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

label_0 = state_label[pdb_id_0.lower()]
label_1 = state_label[pdb_id_1.lower()]
print(
    f"{label_0}: {cont_ref0.sum()} contacts, {cont_uniq_0.sum()} state-specific",
    flush=True,
)
print(
    f"{label_1}: {cont_ref1.sum()} contacts, {cont_uniq_1.sum()} state-specific",
    flush=True,
)
print(f"shared by both states: {cont_shared.sum()}", flush=True)

with open("./output/msa.pkl", "rb") as f:
    positions_kept = pickle.load(f)["positions_kept"]

if name == "kaib":
    ticks = np.arange(0, L + 1, 20)
elif name == "rfah":
    ticks = np.arange(0, L + 1, 30)
else:
    raise ValueError(f"No axis ticks defined for protein family {name}")


## ---------------------------------------------------------------------------
## Figure
## ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"wspace": 0.3})
ax_ll, ax_c0, ax_c1 = axes

ax_ll.plot(ll_train_log, label="Train", color="tab:gray", alpha=0.8)
ax_ll.plot(ll_val_log, label="Validation", color="black", alpha=0.8)
ax_ll.set_xlabel("Number of steps")
ax_ll.set_ylabel("Log-likelihood")
ax_ll.axvline(best_step, color="black", linestyle="--", linewidth=1, alpha=0.6)
ax_ll.legend()

with open(f"{seed_dir}/models/step_{best_step}.pkl", "rb") as f:
    data = pickle.load(f)
    J = np.array(data["params"]["J"])

cont_pred = compute_interaction_scores(J)

cont_pred_full = np.zeros((L, L), dtype=bool)
for idx_i, pos_i in enumerate(positions_kept):
    for idx_j, pos_j in enumerate(positions_kept):
        cont_pred_full[pos_i, pos_j] = cont_pred[idx_i, idx_j]

## shared contacts as a gray backdrop, state-specific contacts in full color;
## together the two layers are the complete reference map of that state
for ax, cont_uniq, marker, color, label in [
    (ax_c0, cont_uniq_0, "o", "tab:blue", label_0),
    (ax_c1, cont_uniq_1, "s", "tab:orange", label_1),
]:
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

## a single Potts model has one coupling matrix, so the same predicted contacts
## are compared against both reference states
rows, cols = np.where(cont_pred_full)
for ax in [ax_c0, ax_c1]:
    ax.plot(rows, cols, "+", markersize=5, label=r"$J$", color="black")
    ax.set_xlim(-1, L + 3)
    ax.set_ylim(-1, L + 3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Residue index")
    ax.set_ylabel("Residue index")
    ## only the upper triangle carries data, so the lower-right corner is always free
    ax.legend(markerscale=1.5, loc="lower right", framealpha=0.9, fontsize=12.5)
    ax.grid(True, linestyle="--", alpha=0.5)
    ## add diagonal line for reference
    ax.plot([-1, L + 3], [0, L + 3], "k-", linewidth=0.6)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

plt.savefig(f"{seed_dir}/potts_model.pdf", bbox_inches="tight")
plt.savefig(f"{seed_dir}/potts_model.eps", bbox_inches="tight")
plt.savefig(f"{seed_dir}/potts_model.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved figure to {seed_dir}/potts_model.png", flush=True)
