import argparse
import os
import pickle

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import matplotlib.pyplot as plt
import numpy as np
import yaml
from run_options import MIXTURE

from pottsmix.potts import compute_energy, compute_pearsonr, zero_sum_gauge

jax.config.update("jax_enable_x64", True)

## shared style file at examples/presentation.mplstyle
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)

parser = argparse.ArgumentParser(
    description="Plot training curves and parameter recovery for the best PottsMix model"
)
parser.add_argument("--L", type=int, default=10)
parser.add_argument("--K", type=int, default=21)
parser.add_argument("--num_train_seqs", type=int, default=30000)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

L = args.L
K = args.K
num_train_seqs = args.num_train_seqs
lr = args.lr
T_init = args.T_init
anneal_steps = args.anneal_steps
num_train_steps = args.num_train_steps

dir_name = MIXTURE.dir_name(args)

# ── data ──────────────────────────────────────────────────────────────────────
with open(f"./data/seqs_L_{L}_K_{K}_n_{num_train_seqs}.pkl", "rb") as f:
    data = pickle.load(f)
    true_params = data["params"]
    train_seqs = data["train_seqs"]
    val_seqs = data["val_seqs"]

# best seed by validation log-likelihood, selected by 04_evaluate_pottsmix.py
with open(f"./output/{dir_name}/best_seed_and_step.yaml", "r") as f:
    seed = int(yaml.safe_load(f)["best_seed"])

# ── LL logs ───────────────────────────────────────────────────────────────────
with open(f"./output/{dir_name}/ll_logs.pkl", "rb") as f:
    ll_logs = pickle.load(f)

ll_train_log = np.array(ll_logs["ll_train_log"][seed])
ll_val_log = np.array(ll_logs["ll_val_log"][seed])

best_val_idx = int(np.argmax(ll_val_log))
best_step = best_val_idx  # steps are 0,1,...,num_train_steps

# ── correlations and alphas from step pkl files ───────────────────────────────
# step 0 has no corr; initialize to 0.
# steps 1+ store corr = (rh0, rJ0, rh1, rJ1) — each component vs single true param

rh0, rJ0, rh1, rJ1 = [], [], [], []
alpha0_log = []

print("Loading step pkl files...", flush=True)
for step in range(num_train_steps + 1):
    with open(f"./output/{dir_name}/seed_{seed}/models/step_{step}.pkl", "rb") as f:
        d = pickle.load(f)

    alpha0_log.append(float(d["alphas"][0]))

    ## computed from the parameters, in the zero-sum gauge (compute_pearsonr)
    a, b = compute_pearsonr(jtu.tree_map(lambda x: x[0], d["params"]), true_params)
    c, e = compute_pearsonr(jtu.tree_map(lambda x: x[1], d["params"]), true_params)
    rh0.append(float(a))
    rJ0.append(float(b))
    rh1.append(float(c))
    rJ1.append(float(e))

    print(
        f"step {step:4d}: rh0={rh0[-1]:.3f}, rJ0={rJ0[-1]:.3f},"
        f" rh1={rh1[-1]:.3f}, rJ1={rJ1[-1]:.3f}",
        flush=True,
    )

rh0 = np.array(rh0)
rJ0 = np.array(rJ0)
rh1 = np.array(rh1)
rJ1 = np.array(rJ1)
alpha0_log = np.array(alpha0_log)
steps = np.arange(num_train_steps + 1)

# ── best-step params for scatter plots ───────────────────────────────────────
with open(f"./output/{dir_name}/seed_{seed}/models/step_{best_step}.pkl", "rb") as f:
    best_data = pickle.load(f)

best_params = best_data["params"]
best_alphas = best_data["alphas"]
Fs = best_data["Fs"][-2:]
alphas = best_data["alphas"]

best_param0 = jtu.tree_map(lambda x: x[0], best_params)
best_param1 = jtu.tree_map(lambda x: x[1], best_params)
F0, F1 = Fs[0], Fs[1]
alpha0, alpha1 = alphas[0], alphas[1]

## the scatter panels compare parameters in the zero-sum gauge; the energies below use
## the parameters as fitted
g_true = zero_sum_gauge(true_params)
g0, g1 = zero_sum_gauge(best_param0), zero_sum_gauge(best_param1)

# ── energy scatter: color by learned assignment ───────────────────────────────
seqs = jnp.concatenate([train_seqs, val_seqs], axis=0)
u0 = compute_energy(seqs, best_param0, batch_size=128) - F0 - jnp.log(alpha0)
u1 = compute_energy(seqs, best_param1, batch_size=128) - F1 - jnp.log(alpha1)


def get_unique_elements(J):
    K, _, L, _ = J.shape
    idx_ij = jnp.array([(i, j) for i in range(K) for j in range(i, K)])
    idx_ab = jnp.array([(a, b) for a in range(L) for b in range(a + 1, L)])
    return J[
        idx_ij[:, 0][:, None],
        idx_ij[:, 1][:, None],
        idx_ab[:, 0][None, :],
        idx_ab[:, 1][None, :],
    ]


# ── figure: 3×4 ───────────────────────────────────────────────────────────────
# last row compares the two learned components against each other; since the
# data come from a single Potts model they should collapse onto the y = x line.
fig, axes = plt.subplots(
    3, 4, figsize=(20, 13.5), gridspec_kw={"wspace": 0.45, "hspace": 0.45}
)
ax_ll, ax_r, ax_alpha, ax_u = axes[0]
ax_h0, ax_J0, ax_h1, ax_J1 = axes[1]
ax_hc, ax_Jc = axes[2][:2]

for ax in axes[2][2:]:
    ax.axis("off")

# ── (a) log-likelihood ────────────────────────────────────────────────────────
ax_ll.plot(steps, ll_train_log, label="Train", alpha=0.8, color="tab:gray")
ax_ll.plot(steps, ll_val_log, label="Validation", alpha=0.8, color="black")
ax_ll.plot(
    best_step, ll_val_log[best_val_idx], "o", color="black", markersize=7, zorder=5
)
ax_ll.set_xlabel("Number of steps")
ax_ll.set_ylabel("Log-likelihood")
ax_ll.legend()

# ── (b) Pearson r ─────────────────────────────────────────────────────────────
ax_r.plot(steps, rJ0, color="tab:blue", linestyle="-", label=r"$r_{J_0}$", alpha=0.8)
ax_r.plot(steps, rJ1, color="tab:orange", linestyle="-", label=r"$r_{J_1}$", alpha=0.8)
ax_r.plot(steps, rh0, color="tab:blue", linestyle="--", label=r"$r_{h_0}$", alpha=0.8)
ax_r.plot(steps, rh1, color="tab:orange", linestyle="--", label=r"$r_{h_1}$", alpha=0.8)
ax_r.plot(best_step, rJ0[best_val_idx], "o", color="black", markersize=7, zorder=5)
ax_r.plot(best_step, rJ1[best_val_idx], "o", color="black", markersize=7, zorder=5)
ax_r.plot(best_step, rh0[best_val_idx], "o", color="black", markersize=7, zorder=5)
ax_r.plot(best_step, rh1[best_val_idx], "o", color="black", markersize=7, zorder=5)
ax_r.set_xlabel("Number of steps")
ax_r.set_ylabel("Pearson correlation \n coefficient")
ax_r.legend(ncol=2, columnspacing=0.8)
ax_r.set_ylim(-0.05, 1.05)

# ── (c) mixing weights over steps ────────────────────────────────────────────
ax_alpha.plot(steps, alpha0_log, color="tab:blue", label=r"$\alpha_0$", alpha=0.8)
ax_alpha.plot(steps, 1 - alpha0_log, color="tab:orange", label=r"$\alpha_1$", alpha=0.8)
ax_alpha.plot(
    best_step, alpha0_log[best_val_idx], "o", color="black", markersize=7, zorder=5
)
ax_alpha.set_xlabel("Number of steps")
ax_alpha.set_ylabel(r"Mixing weight $\alpha$")
ax_alpha.set_ylim(-0.05, 1.05)
ax_alpha.legend()

# ── (d) energy scatter colored by learned assignment ─────────────────────────
ax_u.scatter(u0[::5], u1[::5], s=3, alpha=0.3, color="black", rasterized=True)
ax_u.set_xlabel(r"$G_0(x)$")
ax_u.set_ylabel(r"$G_1(x)$")
_lim = (
    min(np.array(u0).min(), np.array(u1).min()),
    max(np.array(u0).max(), np.array(u1).max()),
)
ax_u.set_xlim(_lim)
ax_u.set_ylim(_lim)
ax_u.set_aspect("equal")
ax_u.yaxis.set_major_locator(ax_u.xaxis.get_major_locator())


# ── learned vs true parameter scatter plots ──────────────────────────────────
def scatter_params(
    ax, true_vals, learned_vals, xlabel, ylabel, alpha=0.4, color="tab:blue", s=3
):
    x = np.array(true_vals).ravel()
    y = np.array(learned_vals).ravel()
    ax.scatter(x, y, s=s, alpha=alpha, color=color, rasterized=True)
    ## the same limits on both axes and a square box, so that the y = x diagonal
    ## runs at 45 degrees
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    pad = 0.05 * (hi - lo)
    lim = (lo - pad, hi + pad)
    ax.plot(lim, lim, "k--", linewidth=1, alpha=0.7, zorder=3)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    r = float(np.corrcoef(x, y)[0, 1])
    ax.text(0.05, 0.95, f"$r$ = {r:.3f}", transform=ax.transAxes, va="top", ha="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


# ── component vs component scatter plots ─────────────────────────────────────
def scatter_components(
    ax, vals0, vals1, xlabel, ylabel, color="tab:gray", s=3, alpha=0.4
):
    x = np.array(vals0).ravel()
    y = np.array(vals1).ravel()
    ax.scatter(x, y, s=s, alpha=alpha, color=color, rasterized=True)

    r = float(np.corrcoef(x, y)[0, 1])
    rmsd = float(np.sqrt(np.mean((x - y) ** 2)))

    lo = min(x.min(), y.min())
    hi = max(x.max(), y.max())
    pad = 0.05 * (hi - lo)
    lim = (lo - pad, hi + pad)
    ax.plot(lim, lim, "k--", linewidth=1, zorder=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    # panels are narrow in the 2x5 grid, so keep the tick labels from colliding
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(ax.xaxis.get_major_locator())

    ax.text(
        0.05,
        0.95,
        f"$r$ = {r:.3f}\nRMSD = {rmsd:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return r, rmsd


scatter_params(
    ax_h0,
    g_true["h"],
    g0["h"],
    r"True $h$",
    r"Learned $h_0$",
    alpha=0.8,
    color="tab:blue",
    s=15,
)
scatter_params(
    ax_J0,
    get_unique_elements(g_true["J"]),
    get_unique_elements(g0["J"]),
    r"True $J$",
    r"Learned $J_0$",
    color="tab:blue",
)
scatter_params(
    ax_h1,
    g_true["h"],
    g1["h"],
    r"True $h$",
    r"Learned $h_1$",
    alpha=0.8,
    color="tab:orange",
    s=15,
)
scatter_params(
    ax_J1,
    get_unique_elements(g_true["J"]),
    get_unique_elements(g1["J"]),
    r"True $J$",
    r"Learned $J_1$",
    color="tab:orange",
)

rh, rmsd_h = scatter_components(
    ax_hc,
    g0["h"],
    g1["h"],
    r"$h_0$",
    r"$h_1$",
    color="tab:gray",
    s=15,
    alpha=0.8,
)
rJ, rmsd_J = scatter_components(
    ax_Jc,
    get_unique_elements(g0["J"]),
    get_unique_elements(g1["J"]),
    r"$J_0$",
    r"$J_1$",
    color="tab:gray",
)

print(
    f"Mixing weights: alpha_0 = {float(best_alphas[0]):.3f}, "
    f"alpha_1 = {float(best_alphas[1]):.3f}",
    flush=True,
)
print(f"component comparison h: r = {rh:.4f}, RMSD = {rmsd_h:.4f}", flush=True)
print(f"component comparison J: r = {rJ:.4f}, RMSD = {rmsd_J:.4f}", flush=True)

# ── subfigure labels ──────────────────────────────────────────────────────────
for ax, label in zip(
    [ax_ll, ax_r, ax_alpha, ax_u, ax_h0, ax_J0, ax_h1, ax_J1, ax_hc, ax_Jc],
    "abcdefghij",
):
    ax.text(
        -0.15,
        1.02,
        label,
        transform=ax.transAxes,
        fontsize=20,
        fontweight="bold",
        va="bottom",
        ha="left",
    )

out_path = f"./output/{dir_name}/summary_figure"
plt.savefig(out_path + ".pdf", bbox_inches="tight")
plt.savefig(out_path + ".eps", bbox_inches="tight")
plt.savefig(out_path + ".png", bbox_inches="tight", dpi=150)
print(f"Figure saved to {out_path}.pdf / .eps / .png", flush=True)
