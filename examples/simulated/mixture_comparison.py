"""Shared pieces of the simulated-example comparisons of the Potts and independent-site
mixtures: the two simulations, the data, and the energies of each sequence under the
selected Potts mixture fit and under the independent-site mixture refitted by EM (as
06_independent_site_mixture.py; best of n_starts fits by validation log-likelihood).
Paths are relative to examples/simulated.
"""

import os
import pickle

import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import yaml
from matplotlib.patches import Patch
from scipy.optimize import minimize_scalar
from scipy.special import log_expit, logsumexp
from scipy.stats import spearmanr

from pottsmix.potts import compute_energy

L, K, N = 10, 21, 30000
CASES = [("two_state", "standard"), ("two_state_coupling", "coupling-only")]


def potts_energies(case, X):
    run = f"./{case}/output/pottsmix_L_{L}_K_{K}_n_{N}"
    with open(f"{run}/best_seed_and_step.yaml") as f:
        s = yaml.safe_load(f)["best_seed"]
    with open(f"{run}/seed_{s}/best_step.yaml") as f:
        st = yaml.safe_load(f)["best_step"]
    with open(f"{run}/seed_{s}/models/step_{st}.pkl", "rb") as f:
        ck = pickle.load(f)
    P, F, A = ck["params"], np.asarray(ck["Fs"][-2:]), np.asarray(ck["alphas"])
    return np.stack(
        [
            np.asarray(
                compute_energy(
                    jnp.asarray(X), jtu.tree_map(lambda x, k=k: x[k], P), batch_size=512
                )
            )
            - F[k]
            - np.log(A[k])
            for k in (0, 1)
        ],
        axis=1,
    )


def one_hot(A):
    o = np.zeros((len(A), L, K))
    o[np.arange(len(A))[:, None], np.arange(L), A] = 1
    return o


def fit_independent_site(Xt, Xv, n_starts=5, seed=0):
    """Best of n_starts EM fits by validation log-likelihood: (log f, log π)."""
    Ot, Ov = one_hot(Xt), one_hot(Xv)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        r = rng.dirichlet([1, 1], size=len(Ot))
        prev = -np.inf
        for _ in range(2000):
            c = np.einsum("nk,nlq->klq", r, Ot) + 0.5
            logf = np.log(c / c.sum(2, keepdims=True))
            logpi = np.log(r.sum(0) / len(r))
            lc = np.einsum("nlq,klq->nk", Ot, logf) + logpi
            ll = logsumexp(lc, axis=1)
            r = np.exp(lc - ll[:, None])
            if abs(ll.mean() - prev) < 1e-10 * abs(ll.mean()):
                break
            prev = ll.mean()
        llv = logsumexp(np.einsum("nlq,klq->nk", Ov, logf) + logpi, axis=1).mean()
        if best is None or llv > best[0]:
            best = (llv, logf, logpi)
    return best[1], best[2]


def independent_site_energies(case, Xt, Xv, X, n_starts=5, seed=0, refit=False):
    """G_k(x) of the sequences X under the best independent-site fit, which is
    fitted once and kept in ./<case>/output/independent_site_L_<L>_K_<K>_n_<N>/
    best_fit_starts_<n_starts>_seed_<seed>.npz (refit=True fits it again)."""
    out = f"./{case}/output/independent_site_L_{L}_K_{K}_n_{N}"
    path = f"{out}/best_fit_starts_{n_starts}_seed_{seed}.npz"
    if os.path.exists(path) and not refit:
        fit = np.load(path)
        logf, logpi = fit["logf"], fit["logpi"]
    else:
        logf, logpi = fit_independent_site(Xt, Xv, n_starts, seed)
        os.makedirs(out, exist_ok=True)
        np.savez(path, logf=logf, logpi=logpi)
    return -(np.einsum("nlq,klq->nk", one_hot(X), logf) + logpi)


def load_data(case):
    """Training and validation sequences and labels, and the true parameters."""
    with open(f"./{case}/data/seqs_L_{L}_K_{K}_alpha0_0.700_n_{N}.pkl", "rb") as f:
        d = pickle.load(f)
    return (
        np.asarray(d["train_seqs"]),
        np.asarray(d["train_labels"]),
        np.asarray(d["val_seqs"]),
        np.asarray(d["val_labels"]),
        d["params"],
    )


def true_energies(params, X):
    """E_k(x) of every sequence under the true parameters of each component."""
    return np.stack(
        [
            np.asarray(
                compute_energy(
                    jnp.asarray(X),
                    jtu.tree_map(lambda x, k=k: x[k], params),
                    batch_size=512,
                )
            )
            for k in (0, 1)
        ],
        axis=1,
    )


def ranking_panels(n_boundary=1000):
    """Per simulation and model, the fitted Δ(x) = G_0(x) - G_1(x) of every validation
    sequence against its true preference E_0(x) - E_1(x), shifted so that zero is the
    Bayes-optimal boundary (the shift c = log Z_1 - log Z_0 + log(α_0 / α_1) is the
    maximum-likelihood offset of a logistic model with unit slope on the labelled
    training sequences), with the Spearman correlations and accuracies; returns
    (rows, panels), panels as (d_true, d, labels, row)."""
    rows, panels = [], []
    for case, title in CASES:
        Xt, yt, Xv, yv, true_params = load_data(case)
        ## the true preference E_0 - E_1 is known up to the constant
        ## c = log Z_1 - log Z_0 + log(α_0 / α_1); the true posterior log-odds of
        ## component 1 is exactly Δ - c, so c is the maximum-likelihood offset of a
        ## logistic model with unit slope, fitted to the labelled training sequences. True
        ## Δ is shifted by it, so that its zero is the Bayes-optimal boundary
        Et_train = true_energies(true_params, Xt)
        dt = Et_train[:, 0] - Et_train[:, 1]
        sign = 2.0 * yt - 1.0
        c = minimize_scalar(
            lambda c, dt=dt, sign=sign: -log_expit(sign * (dt - c)).sum()
        ).x
        Et = true_energies(true_params, Xv)
        d_true = Et[:, 0] - Et[:, 1] - c
        bayes = np.mean((d_true > 0) == (yv == 1))
        print(
            f"{title}: boundary offset c = {c:.3f}; Bayes-optimal accuracy {bayes:.3f}"
        )
        near = np.argsort(np.abs(d_true))[:n_boundary]
        for G, model in [
            (potts_energies(case, Xv), "Potts mixture"),
            (independent_site_energies(case, Xt, Xv, Xv), "independent-site mixture"),
        ]:
            d = G[:, 0] - G[:, 1]
            if spearmanr(d, d_true)[0] < 0:
                d = -d
            ## clustering accuracy against the true labels: G_1 < G_0 (Δ > 0) assigns
            ## component 1
            acc = np.mean((d > 0) == (yv == 1))
            row = {
                "simulation": title,
                "model": model,
                "rho_all": spearmanr(d, d_true)[0],
                "rho_within_0": spearmanr(d[yv == 0], d_true[yv == 0])[0],
                "rho_within_1": spearmanr(d[yv == 1], d_true[yv == 1])[0],
                "rho_boundary": spearmanr(d[near], d_true[near])[0],
                "accuracy": max(acc, 1 - acc),
                "bayes_accuracy": bayes,
            }
            rows.append(row)
            panels.append((d_true, d, yv, row))

    return rows, panels


def draw_ranking(ax, panel, title=None, fontsize=17, square=True):
    d_true, d, y, row = panel
    if square:
        ax.set_box_aspect(1)
    o = np.random.default_rng(0).permutation(len(d))
    ax.scatter(
        d_true[o],
        d[o],
        s=3,
        alpha=0.4,
        c=np.where(y[o] == 0, "tab:blue", "tab:orange"),
        rasterized=True,
    )
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.axvline(0, color="0.4", lw=0.8, ls="--")
    ax.set_xlabel(r"True $\Delta(x)$")
    ax.set_ylabel(r"Fitted $\Delta(x)$")
    ## the statistics as the title: the Spearman correlation with the true Δ over all
    ## sequences and within the true components (the order that decides which
    ## sequences enter a cluster), and the clustering accuracy
    stats = (
        f"$\\rho$ = {row['rho_all']:.2f}, acc. = {row['accuracy']:.3f}\n"
        f"$\\rho$ within comp.: {row['rho_within_0']:.2f},"
        f" {row['rho_within_1']:.2f}"
    )
    ax.set_title(f"{title}\n{stats}" if title else stats, fontsize=fontsize - 1)


LEGEND = [
    Patch(color="tab:blue", label="component 0"),
    Patch(color="tab:orange", label="component 1"),
]
