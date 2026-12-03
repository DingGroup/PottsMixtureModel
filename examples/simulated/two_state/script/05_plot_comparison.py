"""
Comparison plots: Potts MLE vs. PottsMix EM  (1×3 figure)

Saved to ./output/comparison/comparison_L{L}_n{n}.{png,pdf,eps}

  (a) Train and validation ΔLL in one panel (color=model, linestyle=train/validation)
      → dashed vertical lines label the step each model peaks on validation LL
  (b) Pearson r for h0, J0 vs. true theta_0 over training steps
  (c) Pearson r for h1, J1 vs. true theta_1 over training steps
"""

import argparse
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import jax.tree_util as jtu
import yaml
from run_options import MIXTURE, POTTS

from pottsmix.potts import compute_pearsonr

## shared style file at examples/presentation.mplstyle
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)


parser = argparse.ArgumentParser(
    description="Plot PottsMix against a single Potts model fit by MLE"
)
parser.add_argument("--L", type=int, default=10)
parser.add_argument("--K", type=int, default=21)
parser.add_argument("--alpha0", type=float, default=0.7)
parser.add_argument("--num_train_seqs", type=int, default=30000)
parser.add_argument(
    "--si_row",
    help="panel letters (e.g. ghi): restyle as a row of SI Figure S1 (mixture black in"
    " the log-likelihood panel, blue for component 0 and orange for component 1; single"
    " Potts model gray) and write comparison_L<L>_n<n>_si_row.*",
)
MIXTURE.add_arguments(parser)
POTTS.add_arguments(parser)
args = parser.parse_args()

L = args.L
K = args.K
n = args.num_train_seqs
lr = args.lr
T_init = args.T_init
anneal_steps = args.anneal_steps
num_steps = args.num_train_steps
alpha0 = args.alpha0

mix_dir = MIXTURE.dir_name(args)
potts_dir = POTTS.dir_name(args)

# ── log-likelihood logs (already ΔLL relative to step 0) ─────────────────────
with open(f"./output/{mix_dir}/ll_logs.pkl", "rb") as f:
    mix_ll = pickle.load(f)
with open(f"./output/{potts_dir}/ll_logs.pkl", "rb") as f:
    potts_ll = pickle.load(f)

with open(f"./output/{mix_dir}/best_seed_and_step.yaml", "r") as f:
    mix_best_seed = int(yaml.safe_load(f)["best_seed"])

mix_train = np.array(mix_ll["ll_train_log"][mix_best_seed])
mix_val = np.array(mix_ll["ll_val_log"][mix_best_seed])

# alphas_log shape: (num_steps+1, 2)
alphas_log = np.array(mix_ll["alphas_log"][mix_best_seed])

# If learned alpha0 < 0.5, model 0 and 1 are swapped relative to true labels
reverse = bool(alphas_log[-1, 0] <= 0.5)

potts_train = np.array(potts_ll["ll_train_log"][0])
potts_val = np.array(potts_ll["ll_val_log"][0])

steps = np.arange(num_steps + 1)
mix_best_step = int(np.argmax(mix_val))
potts_best_step = int(np.argmax(potts_val))

print(
    f"PottsMix  best validation step: {mix_best_step:4d}  ΔLL = {mix_val[mix_best_step]:.4f}"
)
print(
    f"Potts MLE best validation step: {potts_best_step:4d}  ΔLL = {potts_val[potts_best_step]:.4f}"
)
print(f"Component reverse: {reverse}")

# ── load correlation values from stored step pkl files ────────────────────────
# PottsMix step k stores:
#   corr_f = (fh0, fJ0, fh1, fJ1)  forward: param0↔true0, param1↔true1
#   corr_r = (rh0, rJ0, rh1, rJ1)  reverse: param0↔true1, param1↔true0
# Potts step k stores:
#   corr   = (h0,  J0,  h1,  J1)   single model vs true0 and vs true1
# Step 0 of PottsMix has no corr_f/corr_r; initialize those to 0.

print("Loading correlation logs from step pkl files...")

mix_rh0 = np.zeros(num_steps + 1)
mix_rJ0 = np.zeros(num_steps + 1)
mix_rh1 = np.zeros(num_steps + 1)
mix_rJ1 = np.zeros(num_steps + 1)
potts_rh0 = np.zeros(num_steps + 1)
potts_rJ0 = np.zeros(num_steps + 1)
potts_rh1 = np.zeros(num_steps + 1)
potts_rJ1 = np.zeros(num_steps + 1)

## the correlations are computed here from the stored parameters, in the zero-sum
## gauge (compute_pearsonr), rather than read from the values logged during training
with open(f"./data/seqs_L_{L}_K_{K}_alpha0_{alpha0:.3f}_n_{n}.pkl", "rb") as f:
    true_params = pickle.load(f)["params"]
true0 = jtu.tree_map(lambda x: x[0], true_params)
true1 = jtu.tree_map(lambda x: x[1], true_params)
for step in range(num_steps + 1):
    with open(
        f"./output/{mix_dir}/seed_{mix_best_seed}/models/step_{step}.pkl", "rb"
    ) as f:
        d = pickle.load(f)
    p0 = jtu.tree_map(lambda x: x[0], d["params"])
    p1 = jtu.tree_map(lambda x: x[1], d["params"])
    if reverse:
        ## component 1 best matches true component 0
        p0, p1 = p1, p0
    mix_rh0[step], mix_rJ0[step] = compute_pearsonr(p0, true0)
    mix_rh1[step], mix_rJ1[step] = compute_pearsonr(p1, true1)

    with open(f"./output/{potts_dir}/seed_0/models/step_{step}.pkl", "rb") as f:
        d = pickle.load(f)
    potts_rh0[step], potts_rJ0[step] = compute_pearsonr(d["params"], true0)
    potts_rh1[step], potts_rJ1[step] = compute_pearsonr(d["params"], true1)

    if step % 100 == 0:
        print(f"  step {step}/{num_steps}", flush=True)

os.makedirs("./output/comparison", exist_ok=True)

MIX_COLOR = "tab:blue"
POTTS_COLOR = "tab:orange"


# ── Combined 1×3 figure ───────────────────────────────────────────────────────
fig, (ax_ll, ax_corr0, ax_corr1) = plt.subplots(1, 3, figsize=(16, 4.5))

# ── Panel (a): train + validation ΔLL in one subplot ────────────────────────────────
# color = model,  linestyle = train (solid) / validation (dashed)
ax_ll.plot(
    steps,
    mix_train,
    color=MIX_COLOR,
    linestyle=(0, (4, 2)),
    label="Potts mixture (train)",
    alpha=0.7,
    lw=1.5,
)
ax_ll.plot(
    steps,
    mix_val,
    color=MIX_COLOR,
    linestyle="-",
    label="Potts mixture (validation)",
    alpha=0.7,
    lw=1.5,
)
ax_ll.plot(
    steps,
    potts_train,
    color=POTTS_COLOR,
    linestyle=(0, (4, 2)),
    label="Potts (train)",
    alpha=0.7,
    lw=1.5,
)
ax_ll.plot(
    steps,
    potts_val,
    color=POTTS_COLOR,
    linestyle="-",
    label="Potts (validation)",
    alpha=0.7,
    lw=1.5,
)
# Black dots on the validation curves at the best step for each model
ax_ll.plot(
    mix_best_step, mix_val[mix_best_step], "o", color="black", markersize=7, zorder=5
)
ax_ll.plot(
    potts_best_step,
    potts_val[potts_best_step],
    "o",
    color="black",
    markersize=7,
    zorder=5,
)
ax_ll.set_xlabel("Number of steps")
ax_ll.set_ylabel(r"Log-likelihood")
ax_ll.legend(fontsize=12)

# ── Panel (b): component 0 correlations ──────────────────────────────────────
ax_corr0.plot(
    steps,
    mix_rJ0,
    color=MIX_COLOR,
    linestyle="-",
    label=r"Potts mixture $r_{J_0}$",
    alpha=0.7,
    lw=1.5,
)
ax_corr0.plot(
    steps,
    mix_rh0,
    color=MIX_COLOR,
    linestyle=(0, (4, 2)),
    label=r"Potts mixture $r_{h_0}$",
    alpha=0.7,
    lw=1.5,
)
ax_corr0.plot(
    steps,
    potts_rJ0,
    color=POTTS_COLOR,
    linestyle="-",
    label=r"Potts $r_{J_0}$",
    alpha=0.7,
    lw=1.5,
)
ax_corr0.plot(
    steps,
    potts_rh0,
    color=POTTS_COLOR,
    linestyle=(0, (4, 2)),
    label=r"Potts $r_{h_0}$",
    alpha=0.7,
    lw=1.5,
)
ax_corr0.plot(
    mix_best_step, mix_rJ0[mix_best_step], "o", color="black", markersize=7, zorder=5
)
ax_corr0.plot(
    mix_best_step, mix_rh0[mix_best_step], "o", color="black", markersize=7, zorder=5
)
ax_corr0.plot(
    potts_best_step,
    potts_rJ0[potts_best_step],
    "o",
    color="black",
    markersize=7,
    zorder=5,
)
ax_corr0.plot(
    potts_best_step,
    potts_rh0[potts_best_step],
    "o",
    color="black",
    markersize=7,
    zorder=5,
)
ax_corr0.set_xlabel("Number of steps")
ax_corr0.set_ylabel("Pearson correlation \n coefficient")
ax_corr0.set_ylim(-0.15, 1.05)
ax_corr0.legend(fontsize=12, ncol=2, loc="lower right")

# ── Panel (c): component 1 correlations ──────────────────────────────────────
ax_corr1.plot(
    steps,
    mix_rJ1,
    color=MIX_COLOR,
    linestyle="-",
    label=r"Potts mixture $r_{J_1}$",
    alpha=0.7,
    lw=1.5,
)
ax_corr1.plot(
    steps,
    mix_rh1,
    color=MIX_COLOR,
    linestyle=(0, (4, 2)),
    label=r"Potts mixture $r_{h_1}$",
    alpha=0.7,
    lw=1.5,
)
ax_corr1.plot(
    steps,
    potts_rJ1,
    color=POTTS_COLOR,
    linestyle="-",
    label=r"Potts $r_{J_1}$",
    alpha=0.7,
    lw=1.5,
)
ax_corr1.plot(
    steps,
    potts_rh1,
    color=POTTS_COLOR,
    linestyle=(0, (4, 2)),
    label=r"Potts $r_{h_1}$",
    alpha=0.7,
    lw=1.5,
)
ax_corr1.plot(
    mix_best_step, mix_rJ1[mix_best_step], "o", color="black", markersize=7, zorder=5
)
ax_corr1.plot(
    mix_best_step, mix_rh1[mix_best_step], "o", color="black", markersize=7, zorder=5
)
ax_corr1.plot(
    potts_best_step,
    potts_rJ1[potts_best_step],
    "o",
    color="black",
    markersize=7,
    zorder=5,
)
ax_corr1.plot(
    potts_best_step,
    potts_rh1[potts_best_step],
    "o",
    color="black",
    markersize=7,
    zorder=5,
)
ax_corr1.set_xlabel("Number of steps")
ax_corr1.set_ylabel("Pearson correlation \n coefficient")
ax_corr1.set_ylim(-0.15, 1.05)
ax_corr1.legend(fontsize=12, ncol=2, loc="lower right")

# # ── Subfigure labels ──────────────────────────────────────────────────────────
# for ax, label in zip([ax_ll, ax_corr0, ax_corr1], "abc"):
#     ax.text(
#         -0.12,
#         1.02,
#         label,
#         transform=ax.transAxes,
#         fontsize=24,
#         fontweight="bold",
#         va="bottom",
#         ha="left",
#     )

plt.tight_layout()

out = f"./output/comparison/comparison_L{L}_n{n}"
if args.si_row:
    for ax, mix_color in zip(
        (ax_ll, ax_corr0, ax_corr1), ("black", "tab:blue", "tab:orange")
    ):
        for line in ax.get_lines():
            lab = line.get_label()
            if lab.startswith("Potts mixture"):
                line.set_color(mix_color)
                line.set_alpha(1)
                line.set_linewidth(3)
            elif lab.startswith("Potts"):
                line.set_color("0.6")
                line.set_alpha(1)
                line.set_linewidth(3)
        ## redraw the legend so its handles take the new colors
        ax.legend(fontsize=12, ncol=1 if ax is ax_ll else 2, loc="lower right")
    for ax, label in zip([ax_ll, ax_corr0, ax_corr1], args.si_row):
        ax.text(
            -0.12,
            1.02,
            label,
            transform=ax.transAxes,
            fontsize=20,
            fontweight="bold",
            va="bottom",
            ha="left",
        )
    out += "_si_row"

plt.savefig(out + ".png", dpi=150, bbox_inches="tight")
plt.savefig(out + ".pdf", bbox_inches="tight")
plt.savefig(out + ".eps", bbox_inches="tight")
print(f"Saved {out}.png / .pdf / .eps")
plt.close()
