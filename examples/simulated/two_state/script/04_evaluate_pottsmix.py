import argparse
import pickle

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import matplotlib.pyplot as plt
import numpy as np
import yaml
from bayesmbar import FastMBAR
from run_options import MIXTURE

from pottsmix.mixture import compute_log_likelihood, compute_posterior_prob
from pottsmix.potts import compute_energy

jax.config.update("jax_enable_x64", True)

parser = argparse.ArgumentParser(
    description="Compute train/validation log-likelihoods of saved PottsMix models and select the best seed and step"
)
parser.add_argument("--L", type=int, default=10, help="Number of sites")
parser.add_argument("--K", type=int, default=21, help="Number of states per site")
parser.add_argument(
    "--alpha0", type=float, default=0.7, help="Prior probability for the first state"
)
parser.add_argument(
    "--num_train_seqs",
    type=int,
    default=30000,
    help="Total number of sequences (split 80/20 into train/validation)",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

L = args.L
K = args.K
M = 2
num_train_seqs = args.num_train_seqs
alphas = jnp.array([args.alpha0, 1.0 - args.alpha0])

lr = args.lr
T_init = args.T_init
anneal_steps = args.anneal_steps
num_train_steps = args.num_train_steps

print("=" * 80, flush=True)
print("Experiment settings:", flush=True)
print(f"Sequence length (L): {L}", flush=True)
print(f"Number of states per site (K): {K}", flush=True)
print(f"Total number of sequences: {num_train_seqs}", flush=True)
print(f"Alpha values: {alphas}", flush=True)

print("=" * 80, flush=True)
print("Computing PottsMix log-likelihoods with the following settings:", flush=True)
print(f"Learning rate: {lr}", flush=True)
print(f"Initial temperature: {T_init}", flush=True)
print(f"Annealing steps: {anneal_steps}", flush=True)
print(f"Number of EM training steps: {num_train_steps}", flush=True)
print("=" * 80, flush=True)


with open(
    f"./data/seqs_L_{L}_K_{K}_alpha0_{alphas[0].item():.3f}_n_{num_train_seqs}.pkl",
    "rb",
) as f:
    data = pickle.load(f)
    true_alphas = data["alphas"]
    true_params = data["params"]
    train_seqs = data["train_seqs"]
    train_labels = data["train_labels"]
    val_seqs = data["val_seqs"]
    val_labels = data["val_labels"]

train_weights = jnp.ones(train_seqs.shape[0]) / train_seqs.shape[0]
val_weights = jnp.ones(val_seqs.shape[0]) / val_seqs.shape[0]


ll_val_log = []
ll_train_log = []
alphas_log = []


dir_name = MIXTURE.dir_name(args)


total_num_steps = num_train_steps

for seed in [0, 1, 2, 3, 4]:
    with open(
        f"./output/{dir_name}/seed_{seed}/models/step_{total_num_steps}.pkl",
        "rb",
    ) as f:
        data = pickle.load(f)
        Fs = data["Fs"]

    ll_val_log.append([])
    ll_train_log.append([])
    alphas_log.append([])
    for i, step in enumerate(range(total_num_steps + 1)):
        with open(f"./output/{dir_name}/seed_{seed}/models/step_{step}.pkl", "rb") as f:
            data = pickle.load(f)
            alphas = data["alphas"]
            params = data["params"]

        ll = compute_log_likelihood(val_seqs, params, Fs[2 * i : 2 * i + 2], alphas, 64)
        ll = jnp.sum(ll * val_weights)
        ll_val_log[-1].append(ll)
        alphas_log[-1].append(alphas)

        ll = compute_log_likelihood(
            train_seqs, params, Fs[2 * i : 2 * i + 2], alphas, 64
        )
        ll = jnp.sum(ll * train_weights)
        ll_train_log[-1].append(ll)
        print(
            f"seed {seed}, step {step}: LL_val = {ll_val_log[-1][-1]:.4f}, LL_train = {ll_train_log[-1][-1]:.4f}",
            flush=True,
        )

    ll_val_log[-1] = jnp.array(ll_val_log[-1])
    ll_train_log[-1] = jnp.array(ll_train_log[-1])

    best_idx = jnp.argmax(ll_val_log[-1])
    best_step = range(total_num_steps + 1)[best_idx]
    print(
        f"Best step for seed {seed}: {best_step}, LL_val = {ll_val_log[-1][best_idx] - ll_val_log[-1][0]:.4f}, LL_train = {ll_train_log[-1][best_idx] - ll_train_log[-1][0]:.4f}"
    )

    with open(f"./output/{dir_name}/seed_{seed}/best_step.yaml", "w") as f:
        yaml.dump(
            {
                "best_step": int(best_step),
                "LL_val": float(ll_val_log[-1][best_idx] - ll_val_log[-1][0]),
                "LL_train": float(ll_train_log[-1][best_idx] - ll_train_log[-1][0]),
            },
            f,
        )


ll_train_log = jnp.array(ll_train_log)
ll_val_log = jnp.array(ll_val_log)
alphas_log = jnp.array(alphas_log)

## ── Compare seeds on a common scale ─────────────────────────────────────────
## The free energies of a seed are estimated relative to its reference model
## (component 0 at step 0), so its log-likelihoods are only known up to that
## reference's free energy, which differs between seeds. One MBAR over the step-0
## models of all seeds puts the references, and so all seeds, on a common scale.
seeds = list(range(len(ll_val_log)))
ref_params, ref_samples = [], []
for seed in seeds:
    with open(f"./output/{dir_name}/seed_{seed}/models/step_0.pkl", "rb") as f:
        data = pickle.load(f)
    for m in range(M):
        ref_params.append(jtu.tree_map(lambda x, m=m: x[m], data["params"]))
        ref_samples.append(np.asarray(data["samples"][m]))
ref_x = np.concatenate(ref_samples)
ref_u = np.stack([np.asarray(compute_energy(ref_x, p, 1024)) for p in ref_params])
ref_mbar = FastMBAR(ref_u, np.array([len(s) for s in ref_samples]), verbose=False)
## free energy of each seed's reference relative to seed 0's, and its standard error
ref_offset = np.asarray(ref_mbar.DeltaF[0])[::M]
ref_offset_std = np.asarray(ref_mbar.DeltaF_std[0])[::M]

## best validation log-likelihood of each seed on the common scale, and its
## standard error: the MBAR errors of the two free energies at that step, weighted
## by how much of the validation set each component explains (taking the two errors
## as fully correlated, an upper bound), combined with the error of the offset
best_steps = np.asarray(jnp.argmax(ll_val_log, axis=1))
best_ll_val = np.asarray(jnp.max(ll_val_log, axis=1)) + ref_offset
best_ll_val_std = np.zeros(len(seeds))
for seed in seeds:
    i = int(best_steps[seed])
    with open(
        f"./output/{dir_name}/seed_{seed}/models/step_{total_num_steps}.pkl", "rb"
    ) as f:
        data = pickle.load(f)
        Fs, Fs_std = data["Fs"], np.asarray(data["Fs_std"])[0]
    with open(f"./output/{dir_name}/seed_{seed}/models/step_{i}.pkl", "rb") as f:
        data = pickle.load(f)
    resp = compute_posterior_prob(
        val_seqs, data["params"], Fs[2 * i : 2 * i + 2], data["alphas"], 1.0, 64
    )
    weight = np.asarray(jnp.sum(resp * val_weights[:, None], axis=0))
    std_F = float(weight @ Fs_std[2 * i : 2 * i + 2])
    best_ll_val_std[seed] = np.sqrt(std_F**2 + ref_offset_std[seed] ** 2)

best_seed = int(np.argmax(best_ll_val))
best_step = int(best_steps[best_seed])
## seeds whose best validation log-likelihood is within 2 standard errors of the best
gap_std = np.sqrt(best_ll_val_std**2 + best_ll_val_std[best_seed] ** 2)
tied_seeds = [
    s for s in seeds if best_ll_val[best_seed] - best_ll_val[s] <= 2 * gap_std[s]
]

for seed in seeds:
    print(
        f"seed {seed}: best step {int(best_steps[seed])}, validation LL "
        f"{best_ll_val[seed]:.4f} +/- {best_ll_val_std[seed]:.4f} "
        f"(reference offset {ref_offset[seed]:+.2e} +/- {ref_offset_std[seed]:.1e})",
        flush=True,
    )
print(f"Best seed: {best_seed}, Best step: {best_step}")
print(f"Seeds within 2 standard errors of the best: {tied_seeds}", flush=True)

ll_train_log = ll_train_log - ll_train_log[:, [0]]
ll_val_log = ll_val_log - ll_val_log[:, [0]]

## write best seed and step to a yaml file
with open(f"./output/{dir_name}/best_seed_and_step.yaml", "w") as f:
    yaml.dump(
        {
            "best_seed": best_seed,
            "best_step": best_step,
            "seeds_within_2_std": tied_seeds,
            "best_ll_val": best_ll_val.round(6).tolist(),
            "best_ll_val_std": best_ll_val_std.round(6).tolist(),
            "reference_offset": ref_offset.tolist(),
            "reference_offset_std": ref_offset_std.tolist(),
        },
        f,
    )


## save log-likelihood logs to a pickle file
with open(f"./output/{dir_name}/ll_logs.pkl", "wb") as f:
    pickle.dump(
        {
            "ll_train_log": ll_train_log,
            "ll_val_log": ll_val_log,
            "alphas_log": alphas_log,
        },
        f,
    )


steps = list(range(total_num_steps + 1))

fig, axes = plt.subplots(1, 2, figsize=(4.8 * 2, 3.6))

for ax, ll_log, ylabel in [
    (axes[0], ll_train_log, "Log-Likelihood (Train)"),
    (axes[1], ll_val_log, "Log-Likelihood (Validation)"),
]:
    for seed in range(5):
        ax.plot(steps, ll_log[seed], label=f"Seed {seed}", alpha=0.7, color=f"C{seed}")
    ax.set_xlabel("Step")
    ax.set_ylabel(ylabel)
    ax.grid()

    ax2 = ax.twinx()
    for seed in range(5):
        ax2.plot(
            steps,
            alphas_log[seed, :, 0],
            linestyle="--",
            color=f"C{seed}",
            alpha=0.5,
            label=f"α seed {seed}",
        )
    ax2.set_ylabel("Alpha")
    ax2.set_ylim(0, 1)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7)


plt.tight_layout()
plt.savefig(f"./output/{dir_name}/ll_plot.png")
