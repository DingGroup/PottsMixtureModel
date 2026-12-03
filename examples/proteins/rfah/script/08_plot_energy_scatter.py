import os

## must be set before jax is imported
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import argparse
import pickle

import jax.tree_util as jtu
import matplotlib.pyplot as plt
import numpy as np
import yaml
from run_options import MIXTURE

from pottsmix.potts import compute_energy

## shared style file at examples/presentation.mplstyle
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)

# ── Args ─────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--name", type=str, required=True)
parser.add_argument(
    "--seed",
    type=int,
    help="random seed of the PottsMix run; default: best seed by validation log-likelihood",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

name = args.name
random_seed = args.seed
lr = args.lr
T_init = args.T_init
anneal_steps = args.anneal_steps

dir_name = MIXTURE.dir_name(args)

## default to the best seed by validation log-likelihood, selected by
## 04_evaluate_pottsmix.py
if random_seed is None:
    with open(f"./output/{dir_name}/best_seed_and_step.yaml") as f:
        random_seed = int(yaml.safe_load(f)["best_seed"])

# ── Load model ────────────────────────────────────────────────────────────────
with open(f"./output/{dir_name}/seed_{random_seed}/best_step.yaml") as f:
    best_step = yaml.safe_load(f)["best_step"]

with open(
    f"./output/{dir_name}/seed_{random_seed}/models/step_{best_step}.pkl", "rb"
) as f:
    ckpt = pickle.load(f)
    params = ckpt["params"]
    alphas = ckpt["alphas"]
    ## Fs holds the free energies of every step so far; this step's are the last two
    Fs = ckpt["Fs"][-2:]

with open("./output/msa.pkl", "rb") as f:
    msa_data = pickle.load(f)
    msa = msa_data["msa"]

param0 = jtu.tree_map(lambda x: x[0], params)
param1 = jtu.tree_map(lambda x: x[1], params)
F0, F1 = Fs[0], Fs[1]
alpha0, alpha1 = alphas[0], alphas[1]

# ── Energies ─────────────────────────────────────────────────────────────────
u0 = compute_energy(msa, param0, batch_size=128)
u1 = compute_energy(msa, param1, batch_size=128)

## G_k = u_k - F_k - log(alpha_k) is minus the log joint probability of state k
x_data = u0 - F0 - np.log(alpha0)
y_data = u1 - F1 - np.log(alpha1)

# ── Panel a: energy scatter ───────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(4.8 * 2, 3.6), gridspec_kw={"wspace": 0.4})
ax_u, ax_h = axes

ax_u.scatter(x_data, y_data, color="black", s=5, alpha=0.3)
lim = (min(x_data.min(), y_data.min()), max(x_data.max(), y_data.max()))
ax_u.set_xlim(lim)
ax_u.set_ylim(lim)
ax_u.plot(lim, lim, "k--", linewidth=0.8)
ax_u.set_xlabel(r"$G_0(x)$")
ax_u.set_ylabel(r"$G_1(x)$")
ax_u.set_aspect("equal")
ax_u.set_yticks(ax_u.get_xticks())
ax_u.set_ylim(lim)

ax_h.hist(x_data - y_data, bins=50, color="black", alpha=0.7, density=True)
ax_h.set_xlabel(r"$\Delta(x)$")
ax_h.set_ylabel("Density")

plt.tight_layout()

plt.savefig(
    f"./output/{dir_name}/seed_{random_seed}/energy_scatter.png",
    dpi=300,
    bbox_inches="tight",
)
plt.savefig(
    f"./output/{dir_name}/seed_{random_seed}/energy_scatter.pdf",
    dpi=300,
    bbox_inches="tight",
)
plt.savefig(
    f"./output/{dir_name}/seed_{random_seed}/energy_scatter.eps",
    bbox_inches="tight",
)
