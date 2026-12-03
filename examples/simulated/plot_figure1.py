"""Figure 1 of the manuscript, below its workflow panel (a), and an SI figure of the
parameter recovery, so that their panels line up.

  b-e  as two_state/script/05_plot_pottsmix.py: for the selected Potts mixture fit of
       the two-state example, log-likelihoods, parameter recovery, estimated α_0 and
       clustering accuracy over training; G_0 against G_1
  f-h  as ranking_accuracy.py: fitted against true Δ(x) of the validation sequences,
       for the Potts mixture (f) and the independent-site (IS) mixture (g) on the
       two-state example, and for both (h, left and right) on the coupling-only one
  SI   learned against true h and J of both components, in the zero-sum gauge

Run from examples/simulated after the steps of both examples and of
06_independent_site_mixture.py. Writes figure1.{pdf,eps,png} and
figure1_params_si.{pdf,eps,png}; the manuscript's figure is assembled with the workflow
panel by manuscript/individual_figures/simulated_MSA/figure1.tex.
"""

import os
import pickle

import jax.numpy as jnp
import jax.tree_util as jtu
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Patch
from mixture_comparison import LEGEND, draw_ranking, ranking_panels

from pottsmix.potts import compute_energy, zero_sum_gauge

plt.style.use(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "../presentation.mplstyle")
)
L, K, N, ALPHA0, STEPS = 10, 21, 30000, 0.7, 500
RUN = f"./two_state/output/pottsmix_L_{L}_K_{K}_n_{N}"

## ---- panels a-h: as 05_plot_pottsmix.py of the two-state example
with open(
    f"./two_state/data/seqs_L_{L}_K_{K}_alpha0_{ALPHA0:.3f}_n_{N}.pkl", "rb"
) as f:
    data = pickle.load(f)
true_alphas, true_params = data["alphas"], data["params"]
seqs = jnp.concatenate([data["train_seqs"], data["val_seqs"]])
labels = np.concatenate(
    [np.asarray(data["train_labels"]), np.asarray(data["val_labels"])]
)
with open(f"{RUN}/best_seed_and_step.yaml") as f:
    best = yaml.safe_load(f)
best_seed, best_step = best["best_seed"], best["best_step"]
with open(f"{RUN}/ll_logs.pkl", "rb") as f:
    ll_logs = pickle.load(f)
ll_train_log = ll_logs["ll_train_log"][best_seed]
ll_val_log = ll_logs["ll_val_log"][best_seed]
reverse = not ll_logs["alphas_log"][best_seed][-1][0] > 0.5


def unique_J(J):
    """The elements of a symmetrized J (K, K, L, L) with a <= b and i < j."""
    k, _, n, _ = J.shape
    ab = jnp.array([(a, b) for a in range(k) for b in range(a, k)])
    ij = jnp.array([(i, j) for i in range(n) for j in range(i + 1, n)])
    return J[ab[:, 0][:, None], ab[:, 1][:, None], ij[:, 0][None, :], ij[:, 1][None, :]]


def component(params, k):
    return jtu.tree_map(lambda x: x[k], params)


## parameters are compared in the zero-sum gauge (zero_sum_gauge); the energies of
## panel d use the parameters as fitted
true0 = zero_sum_gauge(component(true_params, 0))
true1 = zero_sum_gauge(component(true_params, 1))
tJ0, tJ1 = unique_J(true0["J"]), unique_J(true1["J"])


def corr(a, b):
    return float(jnp.corrcoef(jnp.ravel(a), jnp.ravel(b))[0, 1])


acc, alpha0_log, rh0, rJ0, rh1, rJ1 = [], [], [], [], [], []
for step in range(STEPS + 1):
    with open(f"{RUN}/seed_{best_seed}/models/step_{step}.pkl", "rb") as f:
        d = pickle.load(f)
    p0 = zero_sum_gauge(component(d["params"], 0))
    p1 = zero_sum_gauge(component(d["params"], 1))
    if reverse:
        p0, p1 = p1, p0
    acc.append(d.get("acc", 0.5))
    alpha0_log.append(1 - d["alphas"][0] if reverse else d["alphas"][0])
    rh0.append(corr(p0["h"], true0["h"]))
    rJ0.append(corr(unique_J(p0["J"]), tJ0))
    rh1.append(corr(p1["h"], true1["h"]))
    rJ1.append(corr(unique_J(p1["J"]), tJ1))
steps = np.arange(STEPS + 1)
best_val_step = steps[int(np.argmax(ll_val_log))]

with open(f"{RUN}/seed_{best_seed}/models/step_{best_step}.pkl", "rb") as f:
    d = pickle.load(f)
order = (1, 0) if reverse else (0, 1)
best0, best1 = (component(d["params"], k) for k in order)
F = [d["Fs"][-2:][k] for k in order]
A = [d["alphas"][k] for k in order]
u0 = np.asarray(compute_energy(seqs, best0, batch_size=128) - F[0] - jnp.log(A[0]))
u1 = np.asarray(compute_energy(seqs, best1, batch_size=128) - F[1] - jnp.log(A[1]))

## ---- the grid: the first two rows as the 20 x 9 in figure of 05_plot_pottsmix.py,
## the third row a little taller for its two-line titles
## the main figure: training (b-e) and ranking (f-h) rows, below the workflow panel a
## that the manuscript adds above it; the parameter scatters go to an SI figure
fig, axes = plt.subplots(
    2,
    4,
    figsize=(20, 9.6),
    gridspec_kw={"wspace": 0.45, "hspace": 0.5, "height_ratios": [1, 1.05]},
)
ax_ll, ax_r, ax_alpha, ax_u = axes[0]
fig_si, axes_si = plt.subplots(1, 4, figsize=(20, 4.9), gridspec_kw={"wspace": 0.45})
ax_h0, ax_J0, ax_h1, ax_J1 = axes_si
vline = {"color": "black", "linestyle": "--", "linewidth": 1, "alpha": 0.6}

ax_ll.plot(steps, ll_train_log, label="Train", alpha=0.8, color="tab:gray")
ax_ll.plot(steps, ll_val_log, label="Validation", alpha=0.8, color="black")
ax_ll.axvline(best_val_step, **vline)
ax_ll.set_xlabel("Number of steps")
ax_ll.set_ylabel("Log-likelihood")
ax_ll.legend()

for y, lab, color, ls in [
    (rJ0, r"$r_{J_0}$", "tab:blue", "-"),
    (rJ1, r"$r_{J_1}$", "tab:orange", "-"),
    (rh0, r"$r_{h_0}$", "tab:blue", "--"),
    (rh1, r"$r_{h_1}$", "tab:orange", "--"),
]:
    ax_r.plot(steps, y, label=lab, alpha=0.8, color=color, linestyle=ls)
ax_r.set_xlabel("Number of steps")
ax_r.set_ylabel("Pearson correlation \n coefficient")
ax_r.axvline(best_val_step, **vline)
ax_r.legend(ncol=2, columnspacing=0.8)
ax_r.set_ylim(-0.05, 1.05)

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
ax_alpha.axvline(best_val_step, **vline)
ax_alpha.legend(fontsize=14)

ax_u.scatter(
    u0,
    u1,
    s=3,
    alpha=0.4,
    c=np.where(labels == 0, "tab:blue", "tab:orange"),
    rasterized=True,
)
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
lim = (min(u0.min(), u1.min()), max(u0.max(), u1.max()))
ax_u.set_xlim(lim)
ax_u.set_ylim(lim)
ax_u.set_aspect("equal")
ax_u.yaxis.set_major_locator(ax_u.xaxis.get_major_locator())
ax_u.plot(lim, lim, "k--", linewidth=1)


def scatter_params(ax, true_vals, learned_vals, xlabel, ylabel, color, alpha=0.4, s=3):
    x, y = np.ravel(true_vals), np.ravel(learned_vals)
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


g0, g1 = zero_sum_gauge(best0), zero_sum_gauge(best1)
scatter_params(
    ax_h0, true0["h"], g0["h"], r"True $h_0$", r"Learned $h_0$", "tab:blue", 0.8, 15
)
scatter_params(
    ax_J0, tJ0, unique_J(g0["J"]), r"True $J_0$", r"Learned $J_0$", "tab:blue"
)
scatter_params(
    ax_h1,
    true1["h"],
    g1["h"],
    r"True $h_1$",
    r"Learned $h_1$",
    "tab:orange",
    0.8,
    15,
)
scatter_params(
    ax_J1, tJ1, unique_J(g1["J"]), r"True $J_1$", r"Learned $J_1$", "tab:orange"
)

## ---- panels i-k: as ranking_accuracy.py, in the same columns
rows, panels = ranking_panels()
short = {"Potts mixture": "Potts mixture", "independent-site mixture": "IS mixture"}
for ax, panel in zip(axes[1], panels):
    draw_ranking(ax, panel, None, 17, square=False)
    ax.set_ylabel(rf"$\Delta(x)$, {short[panel[3]['model']]}")
axes[1, 0].legend(handles=LEGEND, loc="lower right", fontsize="x-small")

## ---- panel letters, at the same place in every panel
lettered = list(axes[0]) + list(axes[1, :3])
for ax, letter in zip(lettered, "bcdefgh"):
    ax.text(
        -0.15,
        1.02 if ax not in axes[1] else 1.2,
        letter,
        transform=ax.transAxes,
        fontsize=20,
        fontweight="bold",
        va="bottom",
        ha="left",
    )

for ext in ("pdf", "eps"):
    fig.savefig(f"figure1.{ext}", bbox_inches="tight")
fig.savefig("figure1.png", bbox_inches="tight", dpi=150)
for ax, letter in zip(axes_si, "abcd"):
    ax.text(
        -0.15,
        1.02,
        letter,
        transform=ax.transAxes,
        fontsize=20,
        fontweight="bold",
        va="bottom",
        ha="left",
    )
for ext in ("pdf", "eps"):
    fig_si.savefig(f"figure1_params_si.{ext}", bbox_inches="tight")
fig_si.savefig("figure1_params_si.png", bbox_inches="tight", dpi=150)
print("Saved figure1.{pdf,eps,png} and figure1_params_si.{pdf,eps,png}")
