"""Mixtures of Potts models, trained with an EM algorithm.

A mixture of M Potts models (see ``pottsmix.potts``) has the probability

    p(x) = sum_m alphas[m] exp(-(E_m(x) - Fs[m])),

with the mixture weights ``alphas`` and the free energies ``Fs`` of its
components, F_m = -log Z_m. The parameters of the components are stacked along a
leading axis of length M: h of shape (M, K, L) and J of shape (M, K, K, L, L).
Each EM step (``em_step``) computes the posterior probability of every component
for every training sequence, sets the weights from them, and takes one gradient
step on h and J, with the model expectations from sequences sampled from each
component. ``compute_free_energy`` estimates the free energies from those samples
with MBAR.
"""

from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jrandom
import jax.tree_util as jtu
import numpy as np
import optax

## importing bayesmbar turns on float64 globally (jax_enable_x64); restore the
## caller's setting so it only applies where we ask for it in compute_free_energy
_x64_before_bayesmbar = jax.config.jax_enable_x64
from bayesmbar import FastMBAR

jax.config.update("jax_enable_x64", _x64_before_bayesmbar)

from functools import partial

from .potts import (
    _compute_energy,
    compute_energy,
    compute_grad,
    l2_grad,
    symmetrize_J,
)


def _compute_posterior_prob(seq, params, Fs, alphas, T):
    """Computing posterior probability of a single sequence."""
    us = jax.vmap(_compute_energy, in_axes=(None, 0))(seq, params)
    us = us - Fs
    log_alphas = jnp.log(alphas + 1e-10)
    prob = jax.nn.softmax((-us + log_alphas) / T)
    return prob


@partial(jax.jit, static_argnames=("batch_size",))
def compute_posterior_prob(seqs, params, Fs, alphas, T, batch_size):
    """Compute posterior probabilities for sequences (E-step in EM algorithm).

    It processes sequences in batches to save memory.

    Parameters
    ----------
    seqs : jnp.ndarray
        Integer-encoded sequences of shape (N, L).
    params : dict
        Potts model parameters with 'h' of shape (M, K, L) and 'J' of shape
        (M, K, K, L, L).
    Fs : jnp.ndarray
        Free energies for each state of shape (M,).
    alphas : jnp.ndarray
        Mixture weights of shape (M,).
    T : float
        Temperature parameter for scaling energies.
    batch_size : int
        Number of sequences to process per batch.

    Returns
    -------
    jnp.ndarray
        Posterior probabilities of shape (N, M) where element (i, m) is the
        probability that sequence i belongs to mixture component m.
    """
    probs = jax.lax.map(
        lambda seq: _compute_posterior_prob(seq, params, Fs, alphas, T),
        seqs,
        batch_size=batch_size,
    )
    return probs


def compute_free_energy(
    seqs_list: list[jnp.ndarray],
    params: dict,
    batch_size: int = 1024,
    verbose: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Estimate free energies of mixture components using BayesMBAR.

    Parameters
    ----------
    seqs_list : list of jnp.ndarray
        List of M arrays containing sequences sampled from each state.
    params : dict
        Potts model parameters with 'h' of shape (M, K, L) and 'J' of shape
        (M, K, K, L, L).
    batch_size : int
        Batch size for energy computation.
    verbose : bool
        Print BayesMBAR progress.

    Returns
    -------
    tuple of jnp.ndarray
        Free energy differences (mode) and standard deviations, both shape (M,).
    """
    M = params["h"].shape[0]
    assert len(seqs_list) == M, (
        "Number of sequence sets must match number of parameter sets."
    )

    seqs_all = jnp.concatenate(seqs_list, axis=0)

    # Compute energies under all parameter sets
    us = []
    for m in range(M):
        param = jtu.tree_map(lambda x, m=m: x[m], params)
        u = compute_energy(seqs_all, param, batch_size)
        us.append(u)

    us = jnp.stack(us, axis=0)
    num_conf = jnp.array([seqs.shape[0] for seqs in seqs_list], dtype=jnp.int32)

    # if M == 2:
    #     bar = BayesBAR(us, num_conf, sample_size=0, verbose=verbose)
    #     if bar.DeltaF_std is None:
    #         bar.DeltaF_std = 1000
    #     return jnp.array([0.0, bar.DeltaF_mode.item()]), jnp.array(
    #         [0.0, bar.DeltaF_std]
    #     )

    # elif M >= 2:
    # mbar = BayesMBAR(us, num_conf, sample_size=100, verbose=verbose)
    # return mbar.DeltaF_mode[0], mbar.DeltaF_std[0]

    ## MBAR needs float64 for its log-sum-exp; enable it only for this call
    with jax.enable_x64(True):
        mbar = FastMBAR(
            np.array(us, dtype=np.float64), np.array(num_conf), verbose=verbose
        )
        return mbar.DeltaF[0], mbar.DeltaF_std[0]


def _compute_log_likelihood(seq, params, Fs, alphas):
    """Computing log-likelihood of a single sequence."""
    u = jax.vmap(_compute_energy, in_axes=(None, 0))(seq, params)
    u = u - Fs
    return jax.nn.logsumexp(-u, b=alphas)


@partial(jax.jit, static_argnames=("batch_size",))
def compute_log_likelihood(seqs, params, Fs, alphas, batch_size):
    """Compute log-likelihoods for sequences under the mixture model.

    It processes sequences in batches to save memory.

    Parameters
    ----------
    seqs : jnp.ndarray
        Integer-encoded sequences of shape (N, L).
    params : dict
        Potts model parameters with 'h' of shape (M, K, L) and 'J' of shape
        (M, K, K, L, L).
    Fs : jnp.ndarray
        Free energies for each state of shape (M,).
    alphas : jnp.ndarray
        Mixture weights of shape (M,).
    batch_size : int
        Number of sequences to process per batch.

    Returns
    -------
    jnp.ndarray
        Log-likelihoods of shape (N,) for each sequence.
    """
    ll = jax.lax.map(
        lambda seq: _compute_log_likelihood(seq, params, Fs, alphas),
        seqs,
        batch_size=batch_size,
    )

    return ll


def init_params_hJ(
    key: jax.Array,
    M: int,
    K: int,
    L: int,
    scale: float = 1e-5,
    keep_same: bool = False,
    symmetric_states: bool = True,
) -> dict:
    """Initialize M Potts models with small random values.

    Parameters
    ----------
    key : jax.Array
        JAX random key.
    M : int
        Number of mixture components.
    K : int
        Alphabet size (e.g., 21 for amino acids).
    L : int
        Sequence length.
    scale : float
        Standard deviation for normal initialization; J is symmetrized after.
    keep_same : bool
        If True, all M models are initialized identically; if False,
        independently.
    symmetric_states : bool
        Make J symmetric in the states too (see ``potts.symmetrize_J``).

    Returns
    -------
    dict
        Parameters with 'h' of shape (M, K, L) and 'J' of shape (M, K, K, L, L).
    """

    params = []
    if keep_same:
        key, subkey1, subkey2 = jrandom.split(key, 3)
        h = jrandom.normal(subkey1, (K, L)) * scale
        J = symmetrize_J(
            jrandom.normal(subkey2, (K, K, L, L)) * scale, symmetric_states
        )
        for m in range(M):
            params.append({"h": h, "J": J})
    else:
        for m in range(M):
            key, subkey1, subkey2 = jrandom.split(key, 3)
            param = {
                "h": jrandom.normal(subkey1, (K, L)) * scale,
                "J": symmetrize_J(
                    jrandom.normal(subkey2, (K, K, L, L)) * scale, symmetric_states
                ),
            }
            params.append(param)

    params = jtu.tree_map(lambda *args: jnp.stack(args), *params)

    return params


def em_step(
    train_seqs: jnp.ndarray,
    seq_weights: jnp.ndarray,
    params: dict,
    Fs: jnp.ndarray,
    alphas: jnp.ndarray,
    T: float,
    seqs_models: jnp.ndarray,
    optimizer_state: Any,
    optimizer: optax.GradientTransformation,
    gradient_batch_size: int = 64,
    prob_batch_size: int = 1024,
    l2_h: float = 0.0,
    l2_J: float = 0.0,
    symmetric_states: bool = True,
) -> tuple[dict, jnp.ndarray, Any, jnp.ndarray, jnp.ndarray]:
    """Perform one EM iteration: E-step (posteriors) and M-step (parameter update).

    E-step computes posterior probabilities. M-step updates alphas analytically
    and updates h, J via gradient descent on log-likelihood.

    Parameters
    ----------
    train_seqs : jnp.ndarray
        Training sequences of shape (N_train, L).
    seq_weights : jnp.ndarray
        Weights for training sequences of shape (N_train,).
    params : dict
        Current Potts parameters.
    Fs : jnp.ndarray
        Free energies of shape (M,).
    alphas : jnp.ndarray
        Mixture weights of shape (M,).
    T : float
        Temperature parameter for scaling energies.
    seqs_models : jnp.ndarray
        Model samples of shape (M, N_model, L).
    optimizer_state : Any
        Optax optimizer state.
    optimizer : optax.GradientTransformation
        Optax optimizer (e.g., optax.adam).
    gradient_batch_size : int
        Batch size for gradient computation.
    prob_batch_size : int
        Batch size for posterior computation.
    l2_h, l2_J : float
        Strengths of the L2 penalty l2_h * sum h**2 + l2_J * sum_{i<j} ||J_ij||**2
        on the parameters of every component (see ``potts.l2_grad``); 0 for no
        penalty.
    symmetric_states : bool
        Keep J symmetric in the states, J_ij(a, b) = J_ij(b, a) (see
        ``potts.compute_grad``); the parameters must start with that symmetry.

    Returns
    -------
    tuple
        Updated params, alphas, optimizer_state, posterior probabilities of
        shape (N_train, M), and the norm of the gradient used in the update.
    """
    # E-step
    posterior_prob = compute_posterior_prob(
        train_seqs, params, Fs, alphas, T, batch_size=prob_batch_size
    )

    # M-step

    # Update alpha analytically
    # alphas_new = jnp.mean(posterior_prob, axis=0)

    alphas_new = jnp.sum(posterior_prob * seq_weights[:, None], axis=0)

    # Update h and J using gradient descent
    # n = train_seqs.shape[0]
    # grads_data = jax.vmap(compute_grad, in_axes=(0, None, 1, None))(
    #     params,
    #     train_seqs,
    #     posterior_prob / n,
    #     gradient_batch_size,
    # )

    grad_fn = partial(compute_grad, symmetric_states=symmetric_states)
    grads_data = jax.vmap(grad_fn, in_axes=(0, None, 1, None))(
        params,
        train_seqs,
        posterior_prob * seq_weights[:, None],
        gradient_batch_size,
    )

    m = seqs_models.shape[0]
    n = seqs_models.shape[1]
    grads_model = jax.vmap(grad_fn, in_axes=(0, 0, 1, None))(
        params,
        seqs_models,
        alphas_new * jnp.ones((n, m)) / n,
        gradient_batch_size,
    )

    grads = jtu.tree_map(lambda x, y: x - y, grads_data, grads_model)
    if l2_h or l2_J:
        grads = jtu.tree_map(jnp.add, grads, l2_grad(params, l2_h, l2_J))
    grads_norm = jnp.sqrt(sum([jnp.sum(g**2) for g in jtu.tree_leaves(grads)]))

    updates, optimizer_state_new = optimizer.update(grads, optimizer_state, params)
    params_new = optax.apply_updates(params, updates)

    return params_new, alphas_new, optimizer_state_new, posterior_prob, grads_norm


def compute_log_likelihood_change(
    seqs: jnp.ndarray,
    params1: dict,
    params2: dict,
    Fs1: jnp.ndarray,
    Fs2: jnp.ndarray,
    alphas1: jnp.ndarray,
    alphas2: jnp.ndarray,
    batch_size: int = 1024,
) -> jnp.ndarray:
    """Compute change in log-likelihood from params1 to params2.

    Useful for monitoring training progress and detecting overfitting by
    comparing changes on training vs. test data.

    Parameters
    ----------
    seqs : jnp.ndarray
        Sequences to evaluate of shape (N, L).
    params1 : dict
        Initial Potts model parameters.
    params2 : dict
        Updated Potts model parameters.
    Fs1 : jnp.ndarray
        Initial free energies of shape (M,).
    Fs2 : jnp.ndarray
        Updated free energies of shape (M,).
    alphas1 : jnp.ndarray
        Initial mixture weights of shape (M,).
    alphas2 : jnp.ndarray
        Updated mixture weights of shape (M,).
    batch_size : int
        Batch size for computation.

    Returns
    -------
    jnp.ndarray
        Change in log-likelihood of shape (N,): ll(params2) - ll(params1).
    """
    ll1 = compute_log_likelihood(seqs, params1, Fs1, alphas1, batch_size=batch_size)
    ll2 = compute_log_likelihood(seqs, params2, Fs2, alphas2, batch_size=batch_size)
    delta_ll = ll2 - ll1

    return delta_ll
