#!/usr/bin/env -S uv run --group examples --group gpu --extra triton python
# fmt: off
#SBATCH --job-name=potts
#SBATCH --time=7-00:00:00
#SBATCH --partition=dinglab
#SBATCH --qos=normal-contrib
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --output=./slurm_output/potts_%A.log
#SBATCH --open-mode=truncate
# fmt: on

"""Maximum-likelihood training of a single (non-mixture) Potts model on a protein MSA.

This is the single-state counterpart of ``02_train_pottsmix.py``: no EM, no
posterior probabilities, no mixture weights and no temperature annealing. The
gradient of the log-likelihood is simply

    grad = <grad_u>_data - <grad_u>_model

where the model expectation is estimated from Gibbs samples of the current
model. Free energies across training steps are tracked incrementally with
FastMBAR so that train/validation log-likelihoods remain comparable between steps.
"""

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
    compute_log_likelihood,
    compute_log_likelihood_change,
    l2_grad,
    make_sample_fn,
    symmetrize_J,
)

## sbatch runs a copy of this script from its spool directory, so look for
## run_options.py in ./script too: every script runs from the example directory
sys.path.insert(0, os.path.abspath("script"))
from run_options import POTTS

jax.config.update("jax_enable_x64", True)

parser = argparse.ArgumentParser(description="Run MLE training for a Potts model")
parser.add_argument(
    "--name", type=str, help="name of the protein family", required=True
)
parser.add_argument(
    "--seed",
    type=int,
    default=0,
    help="random seed for initialization",
)
POTTS.add_arguments(parser)
args = parser.parse_args()


name = args.name
lr = args.lr
random_seed = args.seed
num_train_steps = args.num_train_steps

print("=" * 80, flush=True)
print("Running Potts MLE training with the following settings:", flush=True)
print(f"Protein family: {name}", flush=True)
print(f"Learning rate: {lr}", flush=True)
print(f"Random seed: {random_seed}", flush=True)
print(f"Number of training steps: {num_train_steps}", flush=True)
print(f"L2 penalty: h {args.l2_h:g}, J {args.l2_J:g}", flush=True)
print("=" * 80, flush=True)


dir_name = POTTS.dir_name(args)
POTTS.write_config(args, f"./output/{dir_name}")

# Load data
with open("./output/msa.pkl", "rb") as f:
    data = pickle.load(f)
    train_seqs = data["msa_train"]
    val_seqs = data["msa_val"]

K = 21
L = train_seqs.shape[1]

print("Length of protein sequence:", L, flush=True)

## every sequence counts equally
train_weights = jnp.ones(train_seqs.shape[0]) / train_seqs.shape[0]
val_weights = jnp.ones(val_seqs.shape[0]) / val_seqs.shape[0]

# Initialize parameters
key = jrandom.PRNGKey(random_seed)
key, subkey1, subkey2 = jrandom.split(key, 3)
params = {
    "h": jrandom.normal(subkey1, (K, L)) * 1e-5,
    "J": symmetrize_J(jrandom.normal(subkey2, (K, K, L, L)) * 1e-5),
}

key, subkey = jrandom.split(key)
init_seq = jrandom.choice(subkey, K, shape=(L,))
init_seq = init_seq.astype(jnp.int8)

## parameters for gibbs sampling from potts model
num_scans = 512
burn_in_scans = 2
if L % 2 == 0:
    save_freq = L - 1
else:
    save_freq = L

sample_fn = make_sample_fn(num_scans, burn_in_scans, save_freq)

opt = optax.adam(learning_rate=lr)
opt_state = opt.init(params)

start_time = time.time()
key, subkey = jrandom.split(key)
seqs_model = sample_fn(subkey, params, init_seq)
init_seq = seqs_model[-1]

print(
    f"Initial sampling done, time taken: {time.time() - start_time:.0f}s",
    flush=True,
)

## energies of the samples generated so far, used by MBAR to estimate the free
## energy of every model visited during training. Row i / column block i
## correspond to the model / samples at step i.
stride = 32
u = compute_energy(seqs_model[::stride], params, 128).reshape((1, -1))
num_configs = jnp.array([seqs_model[::stride].shape[0]])

## free energy of the step-0 model is the reference point
Fs = jnp.array([0.0])

os.makedirs(f"./output/{dir_name}/seed_{random_seed}/models", exist_ok=True)
with open(
    f"./output/{dir_name}/seed_{random_seed}/models/step_0.pkl",
    "wb",
) as f:
    pickle.dump(
        {
            "params": params,
            "samples": seqs_model,
            "Fs": Fs,
        },
        f,
    )

ll_train = jnp.sum(
    compute_log_likelihood(train_seqs, params, Fs[-1].item(), 32) * train_weights
).item()
ll_val = jnp.sum(
    compute_log_likelihood(val_seqs, params, Fs[-1].item(), 32) * val_weights
).item()

print(
    f"step000/{num_train_steps}|ll_train: {ll_train:.3f}, ll_val: {ll_val:.3f}",
    flush=True,
)

start_time = time.time()

for idx_step in range(1, num_train_steps + 1):
    ## gradient of the log-likelihood: data average minus model average
    grads_data = compute_grad(params, train_seqs, train_weights, 32)

    n = seqs_model.shape[0]
    grads_model = compute_grad(params, seqs_model, jnp.ones((n,)) / n, 32)

    grads = jtu.tree_map(lambda x, y: x - y, grads_data, grads_model)
    if args.l2_h or args.l2_J:
        grads = jtu.tree_map(jnp.add, grads, l2_grad(params, args.l2_h, args.l2_J))
    grads_norm = jnp.sqrt(sum([jnp.sum(g**2) for g in jtu.tree_leaves(grads)]))

    updates, opt_state = opt.update(grads, opt_state, params)
    params_new = optax.apply_updates(params, updates)

    ## generate samples from updated model
    key, subkey = jrandom.split(key)
    seqs_model_new = sample_fn(subkey, params_new, init_seq)
    init_seq = seqs_model_new[-1]

    ## extend the MBAR energy matrix with the new model (row) and the new
    ## samples (column block)
    ubottom = []
    uright = []
    for i in range(idx_step):
        with open(
            f"./output/{dir_name}/seed_{random_seed}/models/step_{i}.pkl",
            "rb",
        ) as f:
            data = pickle.load(f)
            seqs_model_prev = data["samples"]
            params_prev = data["params"]
            ubottom.append(
                compute_energy(seqs_model_prev[::stride], params_new, 128).reshape(
                    (1, -1)
                )
            )
            uright.append(
                compute_energy(seqs_model_new[::stride], params_prev, 128).reshape(
                    (1, -1)
                )
            )
    ubottom = jnp.concatenate(ubottom, axis=1)
    uright = jnp.concatenate(uright, axis=0)

    urightbottom = compute_energy(seqs_model_new[::stride], params_new, 128).reshape(
        (1, -1)
    )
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
        train_seqs, params, params_new, Fs[-2].item(), Fs[-1].item(), 32
    )
    dll_val = compute_log_likelihood_change(
        val_seqs, params, params_new, Fs[-2].item(), Fs[-1].item(), 32
    )

    dll_train = jnp.sum(dll_train * train_weights).item()
    dll_val = jnp.sum(dll_val * val_weights).item()

    ll_train += dll_train
    ll_val += dll_val

    dF = Fs[-1] - Fs[-2]
    dF_std = mbar.DeltaF_std[-1, -2]

    ## update parameters and samples
    params = params_new
    seqs_model = seqs_model_new

    elapsed_time = time.time() - start_time
    start_time = time.time()

    print(
        f"step{idx_step:03d}/{num_train_steps}|"
        f"dF:{dF:6.2f} ± {dF_std:.2f}|"
        f"dll_train: {dll_train:.3f}, dll_val: {dll_val:.3f}|"
        f"ll_train: {ll_train:.3f}, ll_val: {ll_val:.3f}|"
        f"grads_norm: {grads_norm:.3f}|"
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
            "Fs": Fs,
            "Fs_std": mbar.DeltaF_std,
            "delta_ll_train": dll_train,
            "delta_ll_val": dll_val,
            "ll_train": ll_train,
            "ll_val": ll_val,
            "grads_norm": grads_norm,
            "lr": lr,
        }
        pickle.dump(data, f)
