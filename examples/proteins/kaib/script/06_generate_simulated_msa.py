import argparse
import os
import pickle

import jax.tree_util as jtu
import numpy as np
import yaml
from run_options import MIXTURE

from pottsmix.msa import int2aa
from pottsmix.potts import compute_energy

parser = argparse.ArgumentParser(
    description="Build sub-MSAs of increasing size from sequences sampled from the PottsMix model"
)
parser.add_argument(
    "--name", type=str, help="name of the protein family", required=True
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
random_seed = args.seed
T_init = args.T_init
anneal_steps = args.anneal_steps


print("=" * 80, flush=True)
print(f"Protein family: {name}", flush=True)
print(f"Learning rate: {lr}", flush=True)
print(f"Random seed: {random_seed}", flush=True)
print(f"Initial temperature: {T_init}", flush=True)
print(f"Annealing steps: {anneal_steps}", flush=True)
print("=" * 80, flush=True)

with open("./script/conf.yaml", "r") as file:
    config = yaml.safe_load(file)

dir_name = MIXTURE.dir_name(args)

## default to the best seed by validation log-likelihood, selected by
## 04_evaluate_pottsmix.py
if random_seed is None:
    with open(f"./output/{dir_name}/best_seed_and_step.yaml") as f:
        random_seed = int(yaml.safe_load(f)["best_seed"])


Ns = {"kaib": 1000, "rfah": 500}

with open(f"./output/{dir_name}/seed_{random_seed}/best_step.yaml", "r") as f:
    data = yaml.safe_load(f)
    best_step = data["best_step"]
with open(
    f"./output/{dir_name}/seed_{random_seed}/models/step_{best_step}.pkl", "rb"
) as f:
    data = pickle.load(f)
    params = data["params"]
    samples = data["samples"]
    n = samples.shape[1]

    msa = samples[:, :: n // Ns[name]]
    msa = msa[:, 0 : Ns[name], :]
    msa = msa.reshape(-1, msa.shape[-1])

    param0 = jtu.tree_map(lambda x: x[0], params)
    param1 = jtu.tree_map(lambda x: x[1], params)

    u0 = compute_energy(msa, param0, batch_size=128)
    u1 = compute_energy(msa, param1, batch_size=128)
    du = u0 - u1
    ids = np.arange(len(du))
    ids = ids[np.argsort(du)]

msa = np.array(msa, dtype=np.int8)

## `msa_dict` must be keyed by the original sample index, because
## `write_cluster` looks sequences up by the entries of `ids`, which are
## original indices ordered by du. Reordering `msa` by `ids` here would apply
## the sort permutation a second time at lookup and return the wrong sequences.
msa_dict = {}
for i in range(msa.shape[0]):
    seq = "".join([int2aa(msa[i][j].item()) for j in range(msa[i].shape[0])])
    msa_dict[i] = seq
msa = msa_dict


def write_cluster(msa, ids, dir_name):
    """Write the n most component-0-like (size_<n>_0) and the n most component-1-like
    (size_<n>_1) samples of the ranked ``ids``, each sub-MSA led by the query."""
    for n in range(25, Ns[name] * 2 + 1, 25):
        os.makedirs(f"{dir_name}", exist_ok=True)
        for state, ranked in [(0, ids[:n]), (1, ids[::-1][:n])]:
            with open(f"{dir_name}/size_{n}_{state}.a3m", "w") as f:
                f.write(">query\n")
                f.write(msa["query"] + "\n")
                for seq_id in ranked:
                    f.write(f">{seq_id}\n")
                    f.write(msa[seq_id] + "\n")

        print(f"Generated clusters of size {n} for {dir_name}")


msa["query"] = config["query_seq"][name]

write_cluster(msa, ids, f"./output/{dir_name}/seed_{random_seed}/fold/simulated/msa")
