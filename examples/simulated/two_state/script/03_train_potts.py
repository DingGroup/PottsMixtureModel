#!/usr/bin/env -S uv run --group examples --group gpu --extra triton python
# fmt: off
#SBATCH --job-name=potts
#SBATCH --time=6:00:00
#SBATCH --partition=dinglab
#SBATCH --qos=normal-contrib
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=./slurm_output/potts_%A.log
#SBATCH --open-mode=truncate
# fmt: on

import argparse
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import jax.random as jrandom
import jax.tree_util as jtu
import optax
from bayesmbar import FastMBAR

from pottsmix.potts import (
    compute_energy,
    compute_grad,
    compute_log_likelihood_change,
    compute_pearsonr,
    make_sample_fn,
    symmetrize_J,
)

## sbatch runs a copy of this script from its spool directory, so look for
## run_options.py in ./script too: every script runs from the example directory
sys.path.insert(0, os.path.abspath("script"))
from run_options import POTTS

jax.config.update("jax_enable_x64", True)

parser = argparse.ArgumentParser(description="Run MLE training for Potts model")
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
parser.add_argument(
    "--seed",
    type=int,
    default=0,
    choices=[0, 1, 2, 3, 4],
    help="random seed for initialization",
)
POTTS.add_arguments(parser)
args = parser.parse_args()


L = args.L
K = args.K
M = 2
num_train_seqs = args.num_train_seqs
alpha0 = args.alpha0
alphas = jnp.array([alpha0, 1.0 - alpha0])

lr = args.lr
random_seed = args.seed
num_train_steps = args.num_train_steps

print("=" * 80, flush=True)
print("Experiment settings:", flush=True)
print(f"Sequence length (L): {L}", flush=True)
print(f"Number of states per site (K): {K}", flush=True)
print(f"Total number of sequences: {num_train_seqs}", flush=True)
print(f"Alpha values: {alphas}", flush=True)

print("=" * 80, flush=True)
print("Running Potts MLE training with the following settings:", flush=True)
print(f"Learning rate: {lr}", flush=True)
print(f"Random seed: {random_seed}", flush=True)
print(f"Number of MLE training steps: {num_train_steps}", flush=True)
print("=" * 80, flush=True)


# Load data
with open(
    f"./data/seqs_L_{L}_K_{K}_alpha0_{alpha0:.3f}_n_{num_train_seqs}.pkl",
    "rb",
) as f:
    data = pickle.load(f)
    true_alphas = data["alphas"]
    true_params = data["params"]
    train_seqs = data["train_seqs"]
    train_labels = data["train_labels"]
    val_seqs = data["val_seqs"]
    val_labels = data["val_labels"]

# Initialize parameters
key = jrandom.PRNGKey(random_seed)

key, subkey = jrandom.split(key)
params = {}
params["h"] = jrandom.normal(subkey, shape=(K, L)) * 1e-5
key, subkey = jrandom.split(key)
params["J"] = jrandom.normal(subkey, shape=(K, K, L, L)) * 1e-5
params["J"] = symmetrize_J(params["J"])


def compute_corrcoef(params, true_params):
    true_param0 = jtu.tree_map(lambda x: x[0], true_params)
    true_param1 = jtu.tree_map(lambda x: x[1], true_params)

    h0, J0 = compute_pearsonr(params, true_param0)
    h1, J1 = compute_pearsonr(params, true_param1)

    return h0, J0, h1, J1


## parameters for gibbs sampling from potts model
num_scans = 512
burn_in_scans = 2
if L % 2 == 0:
    save_freq = L - 1
else:
    save_freq = L

sample_fn = make_sample_fn(
    num_scans=num_scans,
    burn_in_scans=burn_in_scans,
    save_freq=save_freq,
)

key = jrandom.PRNGKey(random_seed)
key, subkey = jrandom.split(key)
init_seq = jrandom.choice(subkey, K, shape=(L,))

optimizer = optax.adam(learning_rate=lr)
opt_state = optimizer.init(params)


key, subkey = jrandom.split(key)
seqs_model = sample_fn(subkey, params, init_seq)
init_seq = seqs_model[-1]

h0, J0, h1, J1 = compute_corrcoef(params, true_params)

dir_name = POTTS.dir_name(args)
POTTS.write_config(args, f"./output/{dir_name}")
Fs = jnp.array([0.0])

os.makedirs(f"./output/{dir_name}/seed_{random_seed}/models", exist_ok=True)
with open(f"./output/{dir_name}/seed_{random_seed}/models/step_0.pkl", "wb") as f:
    pickle.dump(
        {"params": params, "samples": seqs_model, "corr": (h0, J0, h1, J1), "Fs": Fs}, f
    )

print(
    f"step000/{num_train_steps}|"
    f"R h0: {h0:.2f}, J0: {J0:.2f}, h1: {h1:.2f}, J1: {J1:.2f}",
    flush=True,
)

stride = 16
u = compute_energy(seqs_model[::stride], params, batch_size=128)
u = u.reshape((1, -1))
num_configs = jnp.array([u.shape[1]])

start_time = time.time()
for idx_step in range(1, num_train_steps + 1):
    n = train_seqs.shape[0]
    grads_data = compute_grad(params, train_seqs, jnp.ones((n,)) / n, batch_size=1024)

    n = seqs_model.shape[0]
    grads_model = compute_grad(params, seqs_model, jnp.ones((n,)) / n, batch_size=1024)

    grads = jax.tree_util.tree_map(lambda x, y: x - y, grads_data, grads_model)
    grad_norm = jnp.sqrt(sum([jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)]))

    updates, opt_state = optimizer.update(grads, opt_state)
    params_new = optax.apply_updates(params, updates)

    key, subkey = jrandom.split(key)
    seqs_model_new = sample_fn(subkey, params_new, init_seq)
    init_seq = seqs_model_new[-1]

    ubottom = []
    uright = []

    for i in range(idx_step):
        with open(
            f"./output/{dir_name}/seed_{random_seed}/models/step_{i}.pkl", "rb"
        ) as f:
            data = pickle.load(f)
        seqs_model_prev = data["samples"]
        params_prev = data["params"]

        ubottom.append(
            compute_energy(
                seqs_model_prev[::stride], params_new, batch_size=128
            ).reshape((1, -1))
        )
        uright.append(
            compute_energy(
                seqs_model_new[::stride], params_prev, batch_size=128
            ).reshape((1, -1))
        )

    ubottom = jnp.concatenate(ubottom, axis=1)
    uright = jnp.concatenate(uright, axis=0)

    urightbottom = compute_energy(
        seqs_model_new[::stride], params_new, batch_size=128
    ).reshape((1, -1))
    ubottom = jnp.concatenate([ubottom, urightbottom], axis=1)

    u = jnp.concatenate([u, uright], axis=1)
    u = jnp.concatenate([u, ubottom], axis=0)

    num_configs = jnp.concatenate(
        [num_configs, jnp.array([seqs_model_new[::stride].shape[0]])], axis=0
    )

    mbar = FastMBAR(u, num_configs, verbose=True, F_init=jnp.concatenate([Fs, Fs[-1:]]))
    Fs = mbar.DeltaF[0]

    ## compute log likelihood change on train and validation set
    dll_train = compute_log_likelihood_change(
        train_seqs, params, params_new, Fs[-2].item(), Fs[-1].item(), batch_size=1024
    )
    dll_train = jnp.mean(dll_train).item()

    dll_val = compute_log_likelihood_change(
        val_seqs, params, params_new, Fs[-2].item(), Fs[-1].item(), batch_size=1024
    )
    dll_val = jnp.mean(dll_val).item()

    dF = Fs[-1] - Fs[-2]
    dF_std = mbar.DeltaF_std[-1, -2]

    # dF = Fs[1]
    # dF_std = Fs_std[1]
    # if np.isnan(dF_std):
    #   dF_std = 0.0

    ## update parameters and samples
    params = params_new
    seqs_model = seqs_model_new

    ## compute correlation coefficients
    h0, J0, h1, J1 = compute_corrcoef(params, true_params)

    dll_train_str = f"{dll_train:.3f}" if dll_train is not None else "N/A"
    dll_val_str = f"{dll_val:.3f}" if dll_val is not None else "N/A"

    elapsed_time = time.time() - start_time
    start_time = time.time()

    print(
        f"step{idx_step + 1:03d}/{num_train_steps}|"
        f"dF:{dF:6.2f} ± {dF_std:.2f}|"
        f"R h0: {h0:.2f}, J0: {J0:.2f}, h1: {h1:.2f}, J1: {J1:.2f}|"
        f"dll_train: {dll_train_str}, dll_val: {dll_val_str}|"
        f"grad norm: {grad_norm:.2e}|"
        f"time: {elapsed_time:.0f}s",
        flush=True,
    )

    with open(
        f"./output/{dir_name}/seed_{random_seed}/models/step_{idx_step}.pkl",
        "wb",
    ) as f:
        data = {
            "params": params,
            "samples": seqs_model,
            "delta_ll_train": dll_train,
            "delta_ll_val": dll_val,
            "corr": (h0, J0, h1, J1),
            "Fs": Fs,
            "Fs_std": mbar.DeltaF_std,
            "grad_norm": grad_norm,
        }
        pickle.dump(data, f)
