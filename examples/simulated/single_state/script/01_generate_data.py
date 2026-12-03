import argparse
import pickle

import jax
import jax.numpy as jnp
import jax.random as jrandom

from pottsmix.potts import make_sample_fn, symmetrize_J

jax.config.update("jax_enable_x64", True)

parser = argparse.ArgumentParser(
    description="Generate train/validation sequences from a single Potts model"
)
parser.add_argument("--L", type=int, default=10, help="Number of sites")
parser.add_argument("--K", type=int, default=21, help="Number of states per site")
parser.add_argument(
    "--num_train_seqs",
    type=int,
    default=30000,
    help="Total number of sequences to generate (split 80/20 into train/validation)",
)
args = parser.parse_args()

L = args.L
K = args.K

num_train_seqs = args.num_train_seqs
num_scans = num_train_seqs
burn_in_scans = 10
save_freq = L * (L - 1) // 2
sample_fn = make_sample_fn(num_scans, burn_in_scans, save_freq)

key = jrandom.PRNGKey(100)

params = {}
key, subkey = jrandom.split(key)
params["h"] = jrandom.normal(subkey, shape=(K, L))
key, subkey = jrandom.split(key)
params["J"] = jrandom.normal(subkey, shape=(K, K, L, L))
params["J"] = symmetrize_J(params["J"])


key, subkey = jrandom.split(key)
init_seq = jrandom.choice(subkey, K, shape=(L,))
init_seq = init_seq.astype(jnp.int8)

key, subkey = jrandom.split(key)
seqs = sample_fn(subkey, params, init_seq)

## split into training and validation sets
num_total = seqs.shape[0]
num_train = int(num_total * 0.8)

key, subkey = jrandom.split(key)
perm = jrandom.permutation(subkey, num_total)
train_indices = perm[:num_train]
val_indices = perm[num_train:]

train_seqs = seqs[train_indices]
val_seqs = seqs[val_indices]

print(f"Train set: {train_seqs.shape}, Validation set: {val_seqs.shape}")
with open(
    f"./data/seqs_L_{L}_K_{K}_n_{num_train_seqs}.pkl",
    "wb",
) as f:
    pickle.dump(
        {
            "params": params,
            "train_seqs": train_seqs,
            "val_seqs": val_seqs,
        },
        f,
    )
