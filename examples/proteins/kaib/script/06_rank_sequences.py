import argparse
import pickle

import jax.numpy as jnp
import jax.tree_util as jtu
import yaml
from run_options import MIXTURE

from pottsmix.potts import compute_log_likelihood

parser = argparse.ArgumentParser(
    description="Rank the MSA sequences by the log-probability ratio of the two PottsMix components"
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


def compute_logprob_ratio(ids, msa, params, Fs, alphas):
    params0 = jtu.tree_map(lambda x: x[0], params)
    params1 = jtu.tree_map(lambda x: x[1], params)

    logprob0 = compute_log_likelihood(msa, params0, Fs[0], batch_size=512) + jnp.log(
        alphas[0]
    )
    logprob1 = compute_log_likelihood(msa, params1, Fs[1], batch_size=512) + jnp.log(
        alphas[1]
    )

    logprobratio = logprob1 - logprob0

    idx = jnp.argsort(logprobratio)
    logprobratio = logprobratio[idx]
    ids = [ids[i] for i in idx]

    return ids, logprobratio


with open("./output/msa.pkl", "rb") as f:
    data = pickle.load(f)
    msa = data["msa"]
    ids = data["ids"]

dir_name = MIXTURE.dir_name(args)

## default to the best seed by validation log-likelihood, selected by
## 04_evaluate_pottsmix.py
if random_seed is None:
    with open(f"./output/{dir_name}/best_seed_and_step.yaml") as f:
        random_seed = int(yaml.safe_load(f)["best_seed"])

with open(f"./output/{dir_name}/seed_{random_seed}/best_step.yaml", "r") as f:
    data = yaml.safe_load(f)
    best_step = data["best_step"]
with open(
    f"./output/{dir_name}/seed_{random_seed}/models/step_{best_step}.pkl", "rb"
) as f:
    data = pickle.load(f)
    params = data["params"]
    alphas = data["alphas"]

    ## the ratio is log p(component 1) - log p(component 0), in the raw component
    ## order of the model
    ## the free energies shift every ratio by the same constant, so they do not change
    ## the ranking that 06_generate_msa.py uses; leave them out
    Fs = jnp.array([0.0, 0.0])
    ids, logprobratio = compute_logprob_ratio(ids, msa, params, Fs, alphas)
    with open(f"./output/{dir_name}/seed_{random_seed}/logprobratio.pkl", "wb") as f:
        pickle.dump({"ids": ids, "logprobratio": logprobratio}, f)

    print(f"Finished processing {dir_name}, best_step: {best_step}", flush=True)
