import argparse
import os
import pickle

import jax.numpy as jnp
import jax.tree_util as jtu
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Patch
from run_options import MIXTURE

from pottsmix.potts import compute_energy, zero_sum_gauge

## shared style file at examples/presentation.mplstyle
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)

parser = argparse.ArgumentParser(
    description="Plot training curves and parameter recovery for the best PottsMix model"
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
    help="Total number of sequences (split 80/20 into train/validation)",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

L = args.L
K = args.K
M = 2
num_train_seqs = args.num_train_seqs
alphas = jnp.array([args.alpha0, 1.0 - args.alpha0])

lr = args.lr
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
print("Plotting PottsMix results with the following settings:", flush=True)
print(f"Learning rate: {lr}", flush=True)
print(f"Initial temperature: {T_init}", flush=True)
print(f"Annealing steps: {anneal_steps}", flush=True)
print(f"Number of EM training steps: {num_train_steps}", flush=True)
print("=" * 80, flush=True)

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

dir_name = MIXTURE.dir_name(args)

# load best_seed_and_step.yaml to get the best seed
with open(f"./output/{dir_name}/best_seed_and_step.yaml", "r") as f:
    best_seed_and_step = yaml.safe_load(f)
best_seed = best_seed_and_step["best_seed"]
best_step = best_seed_and_step["best_step"]


# load the log-likelihood values for all seeds and steps
with open(f"./output/{dir_name}/ll_logs.pkl", "rb") as f:
    ll_logs = pickle.load(f)

stride = 1

ll_train_log = ll_logs["ll_train_log"][best_seed][::stride]
ll_val_log = ll_logs["ll_val_log"][best_seed][::stride]
alphas_log = ll_logs["alphas_log"][best_seed][::stride]


if alphas_log[-1][0] > 0.5:
    reverse = False
else:
    reverse = True


def get_unique_elements(J):
    """Extract unique elements from a symmetrized J of shape (K, K, L, L)."""
    K, _, L, _ = J.shape
    idx_ij = jnp.array([(i, j) for i in range(K) for j in range(i, K)])
    idx_ab = jnp.array([(a, b) for a in range(L) for b in range(a + 1, L)])

    # Shape: (n_ij, n_ab)
    return J[
        idx_ij[:, 0][:, None],
        idx_ij[:, 1][:, None],
        idx_ab[:, 0][None, :],
        idx_ab[:, 1][None, :],
    ]


def compute_corrcoef(params, true_params, reverse=False):
    param0 = jtu.tree_map(lambda x: x[0], params)
    param1 = jtu.tree_map(lambda x: x[1], params)
    true_param0 = jtu.tree_map(lambda x: x[0], true_params)
    true_param1 = jtu.tree_map(lambda x: x[1], true_params)

    if reverse:
        param0, param1 = param1, param0
    ## compared in the zero-sum gauge
    param0, param1 = zero_sum_gauge(param0), zero_sum_gauge(param1)
    true_param0, true_param1 = zero_sum_gauge(true_param0), zero_sum_gauge(true_param1)

    rh0 = jnp.corrcoef(param0["h"].ravel(), true_param0["h"].ravel())[0, 1]
    rh1 = jnp.corrcoef(param1["h"].ravel(), true_param1["h"].ravel())[0, 1]

    rJ0 = jnp.corrcoef(
        get_unique_elements(param0["J"]).ravel(),
        get_unique_elements(true_param0["J"]).ravel(),
    )[0, 1]
    rJ1 = jnp.corrcoef(
        get_unique_elements(param1["J"]).ravel(),
        get_unique_elements(true_param1["J"]).ravel(),
    )[0, 1]

    return rh0, rJ0, rh1, rJ1


acc = []
rh0, rJ0, rh1, rJ1 = [], [], [], []
alpha0_log = []

for step in range(0, num_train_steps + 1, stride):
    with open(
        f"./output/{dir_name}/seed_{best_seed}/models/step_{step}.pkl", "rb"
    ) as f:
        data = pickle.load(f)
        alphas = data["alphas"]
        params = data["params"]

    ## saved accuracy is already max(acc, 1 - acc), independent of component order
    acc.append(data.get("acc", 0.5))
    if reverse:
        alpha0_log.append(1 - alphas[0])
    else:
        alpha0_log.append(alphas[0])

    rh0_, rJ0_, rh1_, rJ1_ = compute_corrcoef(params, true_params, reverse=reverse)
    rh0.append(rh0_)
    rJ0.append(rJ0_)
    rh1.append(rh1_)
    rJ1.append(rJ1_)

    print(
        f"Step {step}: acc = {acc[-1]:.4f}, rh0 = {rh0[-1]:.4f}, rJ0 = {rJ0[-1]:.4f}, rh1 = {rh1[-1]:.4f}, rJ1 = {rJ1[-1]:.4f}",
        flush=True,
    )
acc = np.array(acc)
alpha0_log = np.array(alpha0_log)
rh0 = np.array(rh0)
rJ0 = np.array(rJ0)
rh1 = np.array(rh1)
rJ1 = np.array(rJ1)


steps = np.arange(0, num_train_steps + 1, stride)

# Load best-step params for scatter plots
with open(
    f"./output/{dir_name}/seed_{best_seed}/models/step_{best_step}.pkl", "rb"
) as f:
    best_data = pickle.load(f)
    best_params = best_data["params"]
    Fs = best_data["Fs"][-2:]
    alphas = best_data["alphas"]

if reverse:
    best_param0 = jtu.tree_map(lambda x: x[1], best_params)
    best_param1 = jtu.tree_map(lambda x: x[0], best_params)
    F0, F1 = Fs[1], Fs[0]
    alpha0, alpha1 = alphas[1], alphas[0]
else:
    best_param0 = jtu.tree_map(lambda x: x[0], best_params)
    best_param1 = jtu.tree_map(lambda x: x[1], best_params)
    F0, F1 = Fs[0], Fs[1]
    alpha0, alpha1 = alphas[0], alphas[1]


seqs = jnp.concatenate([train_seqs, val_seqs], axis=0)
u0 = compute_energy(seqs, best_param0, batch_size=128) - F0 - jnp.log(alpha0)
u1 = compute_energy(seqs, best_param1, batch_size=128) - F1 - jnp.log(alpha1)
labels = jnp.concatenate([train_labels, val_labels], axis=0)

true_param0 = jtu.tree_map(lambda x: x[0], true_params)
true_param1 = jtu.tree_map(lambda x: x[1], true_params)


# ── Figure layout: 2 rows × 4 panels ────────────────────────────────────────
fig, axes = plt.subplots(
    2, 4, figsize=(20, 9), gridspec_kw={"wspace": 0.45, "hspace": 0.45}
)
ax_ll, ax_r, ax_alpha, ax_u = axes[0]
ax_h0, ax_J0, ax_h1, ax_J1 = axes[1]

# ── Best validation-LL step ────────────────────────────────────────────────────────
best_val_idx = int(np.argmax(ll_val_log))
best_val_step = steps[best_val_idx]

# ── Panel 1: log-likelihoods ────────────────────────────────────────────────
ax_ll.plot(steps, ll_train_log, label="Train", alpha=0.8, color="tab:gray")
ax_ll.plot(steps, ll_val_log, label="Validation", alpha=0.8, color="black")
ax_ll.axvline(best_val_step, color="black", linestyle="--", linewidth=1, alpha=0.6)
ax_ll.set_xlabel("Number of steps")
ax_ll.set_ylabel("Log-likelihood")
# ax_ll.set_title("Log-likelihood")
ax_ll.legend()

# ── Panel 2: Pearson r for h and J ─────────────────────────────────────────
ax_r.plot(steps, rJ0, label=r"$r_{J_0}$", alpha=0.8, color="tab:blue")
ax_r.plot(steps, rJ1, label=r"$r_{J_1}$", alpha=0.8, color="tab:orange")
ax_r.plot(
    steps,
    rh0,
    label=r"$r_{h_0}$",
    alpha=0.8,
    linestyle="--",
    color="tab:blue",
)
ax_r.plot(
    steps,
    rh1,
    label=r"$r_{h_1}$",
    alpha=0.8,
    linestyle="--",
    color="tab:orange",
)
ax_r.set_xlabel("Number of steps")
ax_r.set_ylabel("Pearson correlation \n coefficient")
ax_r.axvline(best_val_step, color="black", linestyle="--", linewidth=1, alpha=0.6)
ax_r.legend(ncol=2, columnspacing=0.8)
ax_r.set_ylim(-0.05, 1.05)
# ax_r.set_title("Parameter recovery")
# ax_r.legend(fontsize=8)

# ── Panel 3: alpha0 and accuracy (twin axes) ────────────────────────────────
ax_alpha.axhline(
    float(true_alphas[0]),
    color="black",
    linestyle="--",
    alpha=0.8,
    label=r"True $\alpha_0$",
)
ax_alpha.plot(
    steps, alpha0_log, color="tab:blue", label=r"Estimated $\alpha_0$", alpha=0.8
)
ax_alpha.plot(steps, acc, color="tab:green", label="Clustering accuracy", alpha=0.8)
ax_alpha.set_xlabel("Number of steps")
ax_alpha.set_ylabel(r"Estimated $\alpha_0$ / Accuracy")
ax_alpha.set_ylim(-0.05, 1.05)
ax_alpha.axvline(best_val_step, color="black", linestyle="--", linewidth=1, alpha=0.6)
ax_alpha.legend(fontsize=14)
# ax_alpha.legend(lines1 + lines2, labels1 + labels2, fontsize=8)


# ── Panel 4: Energy scatter plot ─────────────────────────────────────────────
colors = np.where(np.array(labels) == 0, "tab:blue", "tab:orange")
ax_u.scatter(u0, u1, s=3, alpha=0.4, c=colors, rasterized=True)
ax_u.set_xlabel(r"$G_0(x)$")
ax_u.set_ylabel(r"$G_1(x)$")
ax_u.legend(
    handles=[
        Patch(color="tab:blue", label="Label 0"),
        Patch(color="tab:orange", label="Label 1"),
    ],
    fontsize="small",
    handlelength=1,
    handleheight=0.8,
)
_lim = (
    min(np.array(u0).min(), np.array(u1).min()),
    max(np.array(u0).max(), np.array(u1).max()),
)
ax_u.set_xlim(_lim)
ax_u.set_ylim(_lim)
ax_u.set_aspect("equal")
ax_u.yaxis.set_major_locator(ax_u.xaxis.get_major_locator())

_u0_line = np.linspace(_lim[0], _lim[1], 200)
_u1_line = _u0_line
ax_u.plot(_u0_line, _u1_line, "k--", linewidth=1, label="Decision boundary")


# ── Bottom row: scatter plots of learned vs true parameters ─────────────────
## the scatter panels compare parameters in the zero-sum gauge; the energies above use
## the parameters as fitted
gt0, gt1 = zero_sum_gauge(true_param0), zero_sum_gauge(true_param1)
g0, g1 = zero_sum_gauge(best_param0), zero_sum_gauge(best_param1)


def scatter_params(
    ax,
    true_vals,
    learned_vals,
    xlabel,
    ylabel,
    equal_range=True,
    alpha=0.4,
    color="tab:blue",
    s=3,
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


scatter_params(
    ax_h0,
    gt0["h"],
    g0["h"],
    r"True $h_0$",
    r"Learned $h_0$",
    equal_range=False,
    alpha=0.8,
    color="tab:blue",
    s=15,
)
scatter_params(
    ax_J0,
    get_unique_elements(gt0["J"]),
    get_unique_elements(g0["J"]),
    r"True $J_0$",
    r"Learned $J_0$",
    color="tab:blue",
)
scatter_params(
    ax_h1,
    gt1["h"],
    g1["h"],
    r"True $h_1$",
    r"Learned $h_1$",
    equal_range=False,
    alpha=0.8,
    color="tab:orange",
    s=15,
)
scatter_params(
    ax_J1,
    get_unique_elements(gt1["J"]),
    get_unique_elements(g1["J"]),
    r"True $J_1$",
    r"Learned $J_1$",
    color="tab:orange",
)

# ── Subfigure labels ─────────────────────────────────────────────────────────
for ax, label in zip(
    [ax_ll, ax_r, ax_alpha, ax_u, ax_h0, ax_J0, ax_h1, ax_J1],
    "abcdefgh",
):
    ax.text(
        -0.15,
        1.02,
        f"{label}",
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
