import argparse
import pickle

import jax
import jax.numpy as jnp
import jax.random as jrandom

from pottsmix.mixture import init_params_hJ
from pottsmix.potts import make_multichain_sample_fn

jax.config.update("jax_enable_x64", True)

parser = argparse.ArgumentParser(
    description="Generate train/validation sequences from a two-component Potts mixture model"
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
    help="Total number of sequences to generate (split 80/20 into train/validation)",
)
args = parser.parse_args()

L = args.L
K = args.K
M = 2

alphas = jnp.array([args.alpha0, 1.0 - args.alpha0])
num_train_seqs = args.num_train_seqs
num_scans = num_train_seqs
burn_in_scans = 10
save_freq = L * (L - 1) // 2
sample_fn = make_multichain_sample_fn(num_scans, burn_in_scans, save_freq)

key = jrandom.PRNGKey(100)
key, subkey = jrandom.split(key)


params = init_params_hJ(subkey, M, K, L, scale=1.0)
key, subkey = jrandom.split(key)
init_seq = jrandom.choice(subkey, K, shape=(M, L))
init_seq = init_seq.astype(jnp.int8)

key, subkeys = jrandom.split(key)
subkeys = jrandom.split(key, M)
seqs = sample_fn(subkeys, params, init_seq)

n0 = int(num_train_seqs * alphas[0])
n1 = num_train_seqs - n0

seqs = jnp.concatenate([seqs[0, :n0, :], seqs[1, :n1, :]], axis=0)
labels = jnp.concatenate(
    [jnp.zeros(n0, dtype=jnp.int8), jnp.ones(n1, dtype=jnp.int8)], axis=0
)


## split into training and validation sets
num_total = seqs.shape[0]
num_train = int(num_total * 0.8)

key, subkey = jrandom.split(key)
perm = jrandom.permutation(subkey, num_total)
train_indices = perm[:num_train]
val_indices = perm[num_train:]

train_seqs = seqs[train_indices]
train_labels = labels[train_indices]
val_seqs = seqs[val_indices]
val_labels = labels[val_indices]

print(f"Train set: {train_seqs.shape}, Validation set: {val_seqs.shape}")
with open(
    f"./data/seqs_L_{L}_K_{K}_alpha0_{alphas[0].item():.3f}_n_{num_train_seqs}.pkl",
    "wb",
) as f:
    pickle.dump(
        {
            "alphas": alphas,
            "params": params,
            "train_seqs": train_seqs,
            "train_labels": train_labels,
            "val_seqs": val_seqs,
            "val_labels": val_labels,
        },
        f,
    )
