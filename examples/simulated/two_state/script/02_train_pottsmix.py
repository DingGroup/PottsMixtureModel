#!/usr/bin/env -S uv run --group examples --group gpu --extra triton python
# fmt: off
#SBATCH --job-name=pottsmix
#SBATCH --time=12:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --cpus-per-task=4
## the Gibbs sampler runs about twice as fast on L40S GPUs as on RTX A5000s: more
## streaming multiprocessors, a higher clock and a larger L2 cache
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=64G
#SBATCH --output=./slurm_output/pottsmix_%A.log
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
import numpy as np
import optax
from bayesmbar import FastMBAR

from pottsmix.mixture import (
    compute_log_likelihood_change,
    em_step,
    init_params_hJ,
)
from pottsmix.potts import (
    compute_energy,
    compute_pearsonr,
    make_multichain_sample_fn,
    make_replica_exchange_sample_fn,
    resolve_backend,
)

## sbatch runs a copy of this script from its spool directory, so look for
## run_options.py in ./script too: every script runs from the example directory
sys.path.insert(0, os.path.abspath("script"))
from run_options import MIXTURE

jax.config.update("jax_enable_x64", True)

parser = argparse.ArgumentParser(description="Run EM training for PottsMix model")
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
parser.add_argument(
    "--sampler",
    choices=["auto", "jax", "triton"],
    default="auto",
    help=(
        "backend of the Gibbs sampler (pottsmix.potts.make_multichain_sample_fn); "
        "auto uses triton when jax-triton is installed and on a GPU"
    ),
)
parser.add_argument(
    "--overwrite",
    action="store_true",
    help="write into a seed directory even if it already holds trained models",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()


L = args.L
K = args.K
M = 2
num_train_seqs = args.num_train_seqs
alphas = jnp.array([args.alpha0, 1.0 - args.alpha0])

lr = args.lr
random_seed = args.seed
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
print("Running PottsMix EM training with the following settings:", flush=True)
print(f"Learning rate: {lr}", flush=True)
print(f"Random seed: {random_seed}", flush=True)
print(f"Initial temperature: {T_init}", flush=True)
print(f"Annealing steps: {anneal_steps}", flush=True)
print(f"Number of EM training steps: {num_train_steps}", flush=True)
sampler = resolve_backend(args.sampler)
print(f"Gibbs sampler: {sampler}", flush=True)
n_chains = args.chains_per_component
print(f"Gibbs chains per component: {n_chains}", flush=True)
n_rungs = args.rungs
## a geometric ladder of coupling scales, from 1 (the model) to lambda_min
lambdas = tuple(np.geomspace(1.0, args.lambda_min, n_rungs).tolist())
if n_rungs > 1:
    print(
        f"Replica exchange: {n_rungs} rungs per chain, coupling scales "
        + ", ".join(f"{x:.3f}" for x in lambdas),
        flush=True,
    )
print("=" * 80, flush=True)


dir_name = MIXTURE.dir_name(args)
## the models of every step are saved here, and every step reads back the models of
## the steps before it, so a new run must not mix with an earlier one
models_dir = f"./output/{dir_name}/seed_{random_seed}/models"
if (
    os.path.isdir(models_dir)
    and any(f.startswith("step_") for f in os.listdir(models_dir))
    and not args.overwrite
):
    raise SystemExit(
        f"{models_dir} already holds trained models; pass --overwrite to replace "
        "them, or train with another --seed"
    )

MIXTURE.write_config(args, f"./output/{dir_name}")

# Load data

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


def compute_corrcoef(params, true_params):
    param0 = jtu.tree_map(lambda x: x[0], params)
    param1 = jtu.tree_map(lambda x: x[1], params)
    true_param0 = jtu.tree_map(lambda x: x[0], true_params)
    true_param1 = jtu.tree_map(lambda x: x[1], true_params)

    fh0, fJ0 = compute_pearsonr(param0, true_param0)
    fh1, fJ1 = compute_pearsonr(param1, true_param1)

    rh0, rJ0 = compute_pearsonr(param0, true_param1)
    rh1, rJ1 = compute_pearsonr(param1, true_param0)
    return fh0, fJ0, fh1, fJ1, rh0, rJ0, rh1, rJ1


# Initialize parameters
key = jrandom.PRNGKey(random_seed)
key, subkey = jrandom.split(key)
params = init_params_hJ(subkey, M, K, L, scale=1e-5)

key, subkey = jrandom.split(key)
## one chain per component samples exactly as before chains_per_component existed;
## with replica exchange, every replica of every ladder has its own sequence
if n_rungs > 1:
    chain_shape = (M, n_chains, n_rungs, L)
elif n_chains > 1:
    chain_shape = (M, n_chains, L)
else:
    chain_shape = (M, L)
init_seq = jrandom.choice(subkey, K, shape=chain_shape)
init_seq = init_seq.astype(jnp.int8)


fh0, fJ0, fh1, fJ1, rh0, rJ0, rh1, rJ1 = compute_corrcoef(params, true_params)
print(
    f"step 0, "
    f"corr_f: h0: {fh0:.3f}, J0: {fJ0:.3f}, h1: {fh1:.3f}, J1: {fJ1:.3f}, "
    f"corr_r: h0: {rh0:.3f}, J0: {rJ0:.3f}, h1: {rh1:.3f}, J1: {rJ1:.3f}",
    flush=True,
)

## parameters for gibbs sampling from potts model
num_scans = 512
burn_in_scans = 2
if L % 2 == 0:
    save_freq = L - 1
else:
    save_freq = L

if n_rungs > 1:
    sample_fn = make_replica_exchange_sample_fn(
        num_scans, lambdas, burn_in_scans, save_freq, backend=sampler
    )
else:
    sample_fn = make_multichain_sample_fn(
        num_scans, burn_in_scans, save_freq, backend=sampler
    )


def draw_samples(key, params, init_seq):
    """Sample every component from init_seq.

    Returns the samples, shape (M, N, L), the sequences to continue from at the
    next step, and the swap acceptance of each pair of neighboring replicas,
    shape (M, n_rungs - 1), or None without replica exchange. Every chain keeps
    every n_chains-th of its sequences, and the chains of a component are pooled,
    so a component has as many samples as one chain kept.
    """
    if n_rungs > 1:
        samples, init_seq, acceptance = sample_fn(key, params, init_seq)
    else:
        samples = sample_fn(jrandom.split(key, M), params, init_seq)
        ## every chain continues from its last kept sequence
        init_seq, acceptance = samples[..., -1, :], None
    return samples[..., ::n_chains, :].reshape(M, -1, L), init_seq, acceptance


def mixing_summary(u, acceptance):
    """R-hat of the energies of each component's samples over its chains, and the
    range of the swap acceptance, for the log. u (M, M N) is the energy of the
    pooled samples of every component (columns, component by component) under
    every component (rows), as the MBAR energy matrix holds them."""
    out = ""
    ## component m's own samples under component m
    u = np.asarray(u).reshape(M, M, -1)[np.arange(M), np.arange(M)]
    if n_chains > 1 and u.shape[1] % n_chains == 0:
        u = u.reshape(M, n_chains, -1)
        N = u.shape[2]
        W = u.var(2, ddof=1).mean(1)
        B = N * u.mean(2).var(1, ddof=1)
        rhat = np.sqrt(((N - 1) / N * W + B / N) / W)
        out += "Rhat: (" + ", ".join(f"{r:.2f}" for r in rhat) + ")|"
    if acceptance is not None:
        a = np.asarray(acceptance)
        out += f"swap: {a.min():.2f}-{a.max():.2f}|"
    return out


## the MBAR equation is solved in batches of this many samples, so its peak GPU
## memory stays at a few GB as the energy matrix of all steps grows
mbar_batch_size = 32768

alphas = jnp.array([0.5, 0.5])
opt = optax.adam(learning_rate=lr)
opt_state = opt.init(params)


start_time = time.time()
key, subkey = jrandom.split(key)
seqs_model, init_seq, acceptance = draw_samples(subkey, params, init_seq)

print(
    f"Initial sampling done, time taken: {time.time() - start_time:.0f}s",
    flush=True,
)

stride = 16
compute_energy = jax.vmap(
    jax.vmap(compute_energy, in_axes=(None, 0, None), out_axes=0),
    in_axes=(0, None, None),
    out_axes=1,
)
u = compute_energy(seqs_model[:, ::stride, :], params, 128)
u = u.reshape((M, -1))

num_configs = jnp.array(
    [len(seqs_model[0][::stride]), len(seqs_model[1][::stride])],
)

mbar = FastMBAR(u, num_configs, verbose=True, batch_size=mbar_batch_size)
Fs = mbar.DeltaF[0]


os.makedirs(f"./output/{dir_name}/seed_{random_seed}/models", exist_ok=True)
with open(
    f"./output/{dir_name}/seed_{random_seed}/models/step_0.pkl",
    "wb",
) as f:
    pickle.dump(
        {
            "params": params,
            "sampler": sampler,
            "chains_per_component": n_chains,
            "lambdas": lambdas,
            "samples": seqs_model,
            "alphas": alphas,
            "Fs": Fs,
        },
        f,
    )

start_time = time.time()

for idx_step in range(1, num_train_steps + 1):
    # Fs, Fs_std = compute_free_energy([seqs_model[i] for i in range(2)], params)
    T = jnp.maximum(1.0, T_init - (idx_step - 1) * (T_init - 1.0) / anneal_steps)
    params_new, alphas_new, opt_state, p, grads_norm = em_step(
        train_seqs,
        train_weights,
        params,
        Fs[-2:],
        alphas,
        T,
        seqs_model,
        opt_state,
        opt,
        gradient_batch_size=32,
        prob_batch_size=32,
    )

    ## which learned component matches which true component is not known a
    ## priori, so score the better of the two possible matchings
    pred = jnp.argmax(p, axis=1)
    acc = jnp.mean(pred == train_labels).item()
    acc = max(acc, 1.0 - acc)

    ## generate samples from updated model
    key, subkey = jrandom.split(key)
    seqs_model_new, init_seq, acceptance = draw_samples(subkey, params_new, init_seq)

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
                compute_energy(
                    seqs_model_prev[:, ::stride, :], params_new, 128
                ).reshape((M, -1))
            )
            uright.append(
                compute_energy(
                    seqs_model_new[:, ::stride, :], params_prev, 128
                ).reshape((M, -1))
            )
    ubottom = jnp.concatenate(ubottom, axis=1)
    uright = jnp.concatenate(uright, axis=0)

    urightbottom = compute_energy(
        seqs_model_new[:, ::stride, :], params_new, 128
    ).reshape((M, -1))
    ubottom = jnp.concatenate([ubottom, urightbottom], axis=1)

    u = jnp.concatenate([u, uright], axis=1)
    u = jnp.concatenate([u, ubottom], axis=0)

    num_configs = jnp.concatenate(
        [
            num_configs,
            jnp.array(
                [len(seqs_model_new[0][::stride]), len(seqs_model_new[1][::stride])],
            ),
        ],
        axis=0,
    )

    mbar = FastMBAR(
        u,
        num_configs,
        verbose=True,
        F_init=jnp.concatenate([Fs, Fs[-2:]]),
        batch_size=mbar_batch_size,
    )
    Fs = mbar.DeltaF[0]

    dll_train = compute_log_likelihood_change(
        train_seqs,
        params,
        params_new,
        Fs[-4:-2],
        Fs[-2:],
        alphas,
        alphas_new,
        batch_size=32,
    )

    dll_val = compute_log_likelihood_change(
        val_seqs,
        params,
        params_new,
        Fs[-4:-2],
        Fs[-2:],
        alphas,
        alphas_new,
        batch_size=32,
    )

    dll_train = jnp.sum(dll_train * train_weights).item()
    dll_val = jnp.sum(dll_val * val_weights).item()

    # dF_std += F0s_std[1] + F1s_std[1]
    dF = Fs[-1] - Fs[-2]
    dF_std = mbar.DeltaF_std[-1, -2]

    ## update parameters and samples
    params = params_new
    alphas = alphas_new
    seqs_model = seqs_model_new
    # Fs = Fs_new

    ## compute correlation coefficients
    fh0, fJ0, fh1, fJ1, rh0, rJ0, rh1, rJ1 = compute_corrcoef(params, true_params)

    dll_train_str = f"{dll_train:.3f}" if dll_train is not None else "N/A"
    dll_val_str = f"{dll_val:.3f}" if dll_val is not None else "N/A"

    elapsed_time = time.time() - start_time
    start_time = time.time()

    print(
        f"step{idx_step:03d}/{num_train_steps}|"
        f"dF:{dF:6.2f} ± {dF_std:.2f}|"
        f"alphas:({alphas[0].item():.3f}, {alphas[1].item():.3f})|"
        f"acc: {acc:.2f}|"
        f"T: {T:.2f}|"
        f"R_f h0: {fh0:.3f}, J0: {fJ0:.3f}, h1: {fh1:.3f}, J1: {fJ1:.3f}|"
        f"R_r h0: {rh0:.3f}, J0: {rJ0:.3f}, h1: {rh1:.3f}, J1: {rJ1:.3f}|"
        f"dll_train: {dll_train_str}, dll_val: {dll_val_str}|"
        f"grads_norm: {grads_norm:.3f}|"
        f"{mixing_summary(urightbottom, acceptance)}"
        f"time: {elapsed_time:.0f}s",
        flush=True,
    )

    with open(
        f"./output/{dir_name}/seed_{random_seed}/models/step_{idx_step}.pkl",
        "wb",
    ) as f:
        data = {
            "params": params,
            "sampler": sampler,
            "chains_per_component": n_chains,
            "lambdas": lambdas,
            "swap_acceptance": acceptance,
            "samples": seqs_model,
            "Fs": Fs,
            "Fs_std": mbar.DeltaF_std,
            "alphas": alphas,
            "delta_ll_train": dll_train,
            "delta_ll_val": dll_val,
            "corr_f": (fh0, fJ0, fh1, fJ1),
            "corr_r": (rh0, rJ0, rh1, rJ1),
            "grads_norm": grads_norm,
            "lr": lr,
            "acc": acc,
        }
        pickle.dump(data, f)
