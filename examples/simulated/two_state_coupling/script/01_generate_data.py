"""Two-component Potts mixture whose components differ only in their couplings.

As 01_generate_data.py of the two-state example, except that the two components are
made to have the same site marginals, so that no independent-site model can tell them
apart: the fields and couplings of both are drawn at random (init_params_hJ, scale
--scale), then the fields of component 1 are adjusted, with its couplings fixed, until
its site marginals match those of component 0. Each round samples component 1, and
moves its fields by --lr times the log ratio of its marginals to the target (the energy
is E(x) = Σ_i h_i(x_i) + Σ_{i<j} J_ij(x_i, x_j) and p(x) ∝ exp(-E(x)), so a state too
frequent gets a higher field), until the mean total-variation distance between the two
components' marginals, each from --n_check sampled sequences, is below --tol.

Writes data/seqs_L_<L>_K_<K>_alpha0_<alpha0>_n_<n>.pkl as the two-state example does,
with the marginal matching recorded under "matching".
"""

import argparse
import pickle

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np

from pottsmix.mixture import init_params_hJ
from pottsmix.potts import make_multichain_sample_fn

jax.config.update("jax_enable_x64", True)

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--L", type=int, default=10, help="Number of sites")
parser.add_argument("--K", type=int, default=21, help="Number of states per site")
parser.add_argument("--alpha0", type=float, default=0.7)
parser.add_argument("--num_train_seqs", type=int, default=30000)
parser.add_argument("--scale", type=float, default=1.0)
parser.add_argument("--chains", type=int, default=64)
parser.add_argument("--n_round", type=int, default=20000, help="samples per round")
parser.add_argument("--n_check", type=int, default=200000, help="samples per check")
parser.add_argument("--lr", type=float, default=0.5)
parser.add_argument("--tol", type=float, default=0.01)
parser.add_argument("--max_rounds", type=int, default=200)
args = parser.parse_args()
L, K, M, C = args.L, args.K, 2, args.chains
save_freq = L * (L - 1) // 2  ## one sequence kept per scan

key = jrandom.PRNGKey(200)
key, subkey = jrandom.split(key)
params = init_params_hJ(subkey, M, K, L, scale=args.scale)
params = {k: np.array(v, dtype=np.float64) for k, v in params.items()}


def sample(component, n, key):
    """n sequences of one component, from C chains."""
    fn = sample_fns.setdefault(n, make_multichain_sample_fn(-(-n // C), 10, save_freq))
    p = {k: jnp.asarray(v[component : component + 1]) for k, v in params.items()}
    k1, k2 = jrandom.split(key)
    init = jrandom.choice(k1, K, shape=(1, C, L)).astype(jnp.int8)
    s = np.asarray(fn(k2[None], p, init)).reshape(-1, L)
    return s[:n]


sample_fns = {}


def marginals(s):
    f = np.zeros((K, L))
    for i in range(L):
        f[:, i] = np.bincount(s[:, i], minlength=K) / len(s)
    return f


def tv(f, g):
    return float(0.5 * np.abs(f - g).sum(0).mean())


key, subkey = jrandom.split(key)
f_target = marginals(sample(0, args.n_check, subkey))
key, subkey = jrandom.split(key)
start_tv = tv(marginals(sample(1, args.n_check, subkey)), f_target)
print(f"before matching: marginal TV {start_tv:.4f}", flush=True)
eps = 1.0 / args.n_round
for r in range(args.max_rounds):
    key, subkey = jrandom.split(key)
    f1 = marginals(sample(1, args.n_round, subkey))
    params["h"][1] += args.lr * (np.log(f1 + eps) - np.log(f_target + eps))
    if r % 10 == 9:
        key, subkey = jrandom.split(key)
        cur = tv(marginals(sample(1, args.n_check, subkey)), f_target)
        print(f"round {r + 1}: marginal TV {cur:.4f}", flush=True)
        if cur < args.tol:
            break
## the sampling noise floor: two independent samples of component 0
key, k1, k2 = jrandom.split(key, 3)
noise = tv(
    marginals(sample(0, args.n_check, k1)), marginals(sample(0, args.n_check, k2))
)
key, subkey = jrandom.split(key)
final_tv = tv(marginals(sample(1, args.n_check, subkey)), f_target)
print(f"final marginal TV {final_tv:.4f} (sampling noise {noise:.4f})", flush=True)

## the sequences, as in the two-state example
alphas = jnp.array([args.alpha0, 1.0 - args.alpha0])
n0 = int(args.num_train_seqs * args.alpha0)
n1 = args.num_train_seqs - n0
key, k0, k1 = jrandom.split(key, 3)
seqs = np.concatenate([sample(0, n0, k0), sample(1, n1, k1)]).astype(np.int8)
labels = np.concatenate([np.zeros(n0, np.int8), np.ones(n1, np.int8)])
key, subkey = jrandom.split(key)
perm = np.asarray(jrandom.permutation(subkey, len(seqs)))
n_train = int(len(seqs) * 0.8)
tr, va = perm[:n_train], perm[n_train:]
f_data = [marginals(seqs[labels == k]) for k in (0, 1)]
print(
    f"Train set: {seqs[tr].shape}, Validation set: {seqs[va].shape}; marginal TV"
    f" between the components in the data {tv(*f_data):.4f}",
    flush=True,
)
with open(
    f"./data/seqs_L_{L}_K_{K}_alpha0_{args.alpha0:.3f}_n_{args.num_train_seqs}.pkl",
    "wb",
) as f:
    pickle.dump(
        {
            "alphas": alphas,
            "params": {k: jnp.asarray(v) for k, v in params.items()},
            "train_seqs": jnp.asarray(seqs[tr]),
            "train_labels": jnp.asarray(labels[tr]),
            "val_seqs": jnp.asarray(seqs[va]),
            "val_labels": jnp.asarray(labels[va]),
            "matching": {
                "tv_before": start_tv,
                "tv_after": final_tv,
                "tv_noise": noise,
                "rounds": r + 1,
            },
        },
        f,
    )
