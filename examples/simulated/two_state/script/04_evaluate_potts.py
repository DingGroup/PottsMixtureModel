import argparse
import pickle

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import yaml
from run_options import POTTS

from pottsmix.potts import compute_log_likelihood

jax.config.update("jax_enable_x64", True)

parser = argparse.ArgumentParser(
    description="Compute train/validation log-likelihoods of saved Potts MLE models and select the best step"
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
POTTS.add_arguments(parser)
args = parser.parse_args()

L = args.L
K = args.K
M = 2
num_train_seqs = args.num_train_seqs
alphas = jnp.array([args.alpha0, 1.0 - args.alpha0])

lr = args.lr
num_train_steps = args.num_train_steps

print("=" * 80, flush=True)
print("Experiment settings:", flush=True)
print(f"Sequence length (L): {L}", flush=True)
print(f"Number of states per site (K): {K}", flush=True)
print(f"Total number of sequences: {num_train_seqs}", flush=True)
print(f"Alpha values: {alphas}", flush=True)

print("=" * 80, flush=True)
print("Computing Potts log-likelihoods with the following settings:", flush=True)
print(f"Learning rate: {lr}", flush=True)
print(f"Number of MLE training steps: {num_train_steps}", flush=True)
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


dir_name = POTTS.dir_name(args)


total_num_steps = num_train_steps

for seed in [0]:
    with open(
        f"./output/{dir_name}/seed_{seed}/models/step_{total_num_steps}.pkl",
        "rb",
    ) as f:
        data = pickle.load(f)
        Fs = data["Fs"]

    ll_val_log.append([])
    ll_train_log.append([])
    for i, step in enumerate(range(total_num_steps + 1)):
        with open(f"./output/{dir_name}/seed_{seed}/models/step_{step}.pkl", "rb") as f:
            data = pickle.load(f)
            params = data["params"]

        ll = compute_log_likelihood(val_seqs, params, Fs[i], 64)
        ll = jnp.sum(ll * val_weights)
        ll_val_log[-1].append(ll)

        ll = compute_log_likelihood(train_seqs, params, Fs[i], 64)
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

ll_train_log = ll_train_log - ll_train_log[:, [0]]
ll_val_log = ll_val_log - ll_val_log[:, [0]]


best_seed = jnp.argmax(jnp.max(ll_val_log, axis=1))
best_idx = jnp.argmax(ll_val_log[best_seed])
best_step = range(total_num_steps + 1)[best_idx]
print(f"Best seed: {best_seed}, Best step: {best_step}")

## write best seed and step to a yaml file
with open(f"./output/{dir_name}/best_seed_and_step.yaml", "w") as f:
    yaml.dump({"best_seed": int(best_seed), "best_step": int(best_step)}, f)


## save log-likelihood logs to a pickle file
with open(f"./output/{dir_name}/ll_logs.pkl", "wb") as f:
    pickle.dump(
        {
            "ll_train_log": ll_train_log,
            "ll_val_log": ll_val_log,
        },
        f,
    )


steps = list(range(total_num_steps + 1))

fig, axes = plt.subplots(1, 2, figsize=(4.8 * 2, 3.6))
for ax, ll_log, ylabel in [
    (axes[0], ll_train_log, "Log-Likelihood (Train)"),
    (axes[1], ll_val_log, "Log-Likelihood (Validation)"),
]:
    for seed in range(1):
        ax.plot(steps, ll_log[seed], label=f"Seed {seed}", alpha=0.7, color=f"C{seed}")
    ax.set_xlabel("Step")
    ax.set_ylabel(ylabel)
    ax.grid()

    lines1, labels1 = ax.get_legend_handles_labels()
    ax.legend(lines1, labels1, fontsize=7)

plt.tight_layout()
plt.savefig(f"./output/{dir_name}/ll_plot.png")
