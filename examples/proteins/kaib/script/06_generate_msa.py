import argparse
import os
import pickle

import yaml
from run_options import MIXTURE

from pottsmix.msa import read_a3m

parser = argparse.ArgumentParser(
    description="Build sub-MSAs of increasing size from the ranked MSA sequences"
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

Ns = {"kaib": 1000, "rfah": 500}


def write_cluster(msa, ids, dir_name):
    """Write the n most component-0-like (size_<n>_0) and the n most component-1-like
    (size_<n>_1) sequences of the ranked ``ids``, each sub-MSA led by the query.

    The query is left out of the ranking before the top n are taken, so every
    sub-MSA holds the query plus exactly n other sequences."""
    ## the query is written first in every sub-MSA; ranking it too would repeat it,
    ## and skipping it after slicing would leave n - 1 other sequences
    ids = [seq_id for seq_id in ids if seq_id != "query"]
    for n in range(25, 2 * Ns[name] + 1, 25):
        os.makedirs(f"{dir_name}", exist_ok=True)
        for state, ranked in [(0, ids[:n]), (1, ids[::-1][:n])]:
            with open(f"{dir_name}/size_{n}_{state}.a3m", "w") as f:
                f.write(">query\n")
                f.write(msa["query"] + "\n")
                for seq_id in ranked:
                    f.write(f">{seq_id}\n")
                    f.write(msa[seq_id] + "\n")

        print(f"Generated clusters of size {n} for {dir_name}")


dir_name = MIXTURE.dir_name(args)

## default to the best seed by validation log-likelihood, selected by
## 04_evaluate_pottsmix.py
if random_seed is None:
    with open(f"./output/{dir_name}/best_seed_and_step.yaml") as f:
        random_seed = int(yaml.safe_load(f)["best_seed"])

msa = read_a3m(f"./data/{config['msa_file'][name]}")


## MSA sequence ids, from most component-0-like to most component-1-like (06_rank_sequences.py)
with open(f"./output/{dir_name}/seed_{random_seed}/logprobratio.pkl", "rb") as f:
    ids = pickle.load(f)["ids"]

write_cluster(msa, ids, f"./output/{dir_name}/seed_{random_seed}/fold/natural/msa")
