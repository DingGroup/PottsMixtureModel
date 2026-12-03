import itertools
import subprocess
import sys

import jax
import jax.numpy as jnp
import jax.random as jrandom
import jax.tree_util as jtu
import numpy as np
import pytest

from pottsmix.mixture import (
    compute_free_energy,
    compute_log_likelihood,
    compute_posterior_prob,
    init_params_hJ,
)
from pottsmix.potts import compute_energy

K, L = 3, 4
BATCH_SIZE = 4


def make_mixture(M, seed=0):
    key_params, key_F, key_alpha = jrandom.split(jrandom.PRNGKey(seed), 3)
    params = init_params_hJ(key_params, M, K, L, scale=0.5)
    Fs = jrandom.normal(key_F, (M,))
    alphas = jax.nn.softmax(jrandom.normal(key_alpha, (M,)))
    return params, Fs, alphas


def component_energies(seqs, params):
    """Energies of seqs under each mixture component, shape (N, M)."""
    M = params["h"].shape[0]
    return jnp.stack(
        [
            compute_energy(seqs, jtu.tree_map(lambda x, m=m: x[m], params), BATCH_SIZE)
            for m in range(M)
        ],
        axis=1,
    )


@pytest.mark.parametrize("T", [1.0, 2.0])
@pytest.mark.parametrize("M", [1, 2, 3])
@pytest.mark.parametrize("N", [0, 3, 4, 10])
def test_posterior_prob(N, M, T):
    params, Fs, alphas = make_mixture(M)
    seqs = jrandom.randint(jrandom.PRNGKey(N), (N, L), 0, K)

    ## Bayes' rule: p(m | x) ∝ (alpha_m exp(F_m - u_m(x)))^(1/T)
    u = component_energies(seqs, params)
    w = (alphas * jnp.exp(Fs - u)) ** (1 / T)
    expected = w / w.sum(axis=1, keepdims=True)

    probs = compute_posterior_prob(seqs, params, Fs, alphas, T, BATCH_SIZE)

    assert probs.shape == (N, M)
    np.testing.assert_allclose(probs, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("M", [1, 2, 3])
@pytest.mark.parametrize("N", [0, 3, 4, 10])
def test_log_likelihood_batching(N, M):
    params, Fs, alphas = make_mixture(M)
    seqs = jrandom.randint(jrandom.PRNGKey(N), (N, L), 0, K)

    u = component_energies(seqs, params)
    expected = jax.nn.logsumexp(Fs - u, b=alphas, axis=1)

    ll = compute_log_likelihood(seqs, params, Fs, alphas, BATCH_SIZE)

    np.testing.assert_allclose(ll, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("M", [1, 3])
def test_log_likelihood_is_normalized(M):
    """With F_m = -log Z_m, the mixture likelihood sums to 1 over all sequences."""
    params, _, alphas = make_mixture(M)
    states = jnp.array(list(itertools.product(range(K), repeat=L)))

    u = component_energies(states, params)
    Fs = -jax.nn.logsumexp(-u, axis=0)

    ll = compute_log_likelihood(states, params, Fs, alphas, BATCH_SIZE)

    np.testing.assert_allclose(jnp.exp(ll).sum(), 1.0, rtol=1e-5)


@pytest.mark.parametrize("x64", [False, True])
def test_import_preserves_x64_setting(x64):
    """Importing pottsmix.mixture must not change the caller's float64 setting,
    even though bayesmbar turns it on at import. Run in a fresh interpreter so
    imports from other tests do not interfere."""
    code = (
        "import jax\n"
        f"jax.config.update('jax_enable_x64', {x64})\n"
        "import pottsmix.mixture\n"
        f"assert jax.config.jax_enable_x64 is {x64}, jax.config.jax_enable_x64\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_compute_free_energy():
    """Free energy differences estimated from exact samples match the exact
    values, and float64 does not leak out of the call."""
    M, num_samples = 3, 5000
    params, _, _ = make_mixture(M)
    states = jnp.array(list(itertools.product(range(K), repeat=L)))

    ## exact free energies F_m = -log Z_m by enumeration
    u = component_energies(states, params)
    F_exact = -jax.nn.logsumexp(-u, axis=0)
    dF_exact = F_exact - F_exact[0]

    ## draw exact samples from each component
    keys = jrandom.split(jrandom.PRNGKey(3), M)
    seqs_list = [
        states[
            jrandom.choice(
                keys[m],
                states.shape[0],
                (num_samples,),
                p=jnp.exp(-u[:, m] + F_exact[m]),
            )
        ]
        for m in range(M)
    ]

    dF, dF_std = compute_free_energy(seqs_list, params, batch_size=BATCH_SIZE)

    assert dF.shape == (M,)
    assert np.all(np.abs(dF - dF_exact) <= 5 * dF_std + 1e-3)
    assert not jax.config.jax_enable_x64
    assert jnp.ones(1).dtype == jnp.float32


def test_em_step_l2_penalty_adds_its_gradient():
    ## with plain gradient descent at rate 1, the L2 penalty moves every
    ## parameter by minus its gradient on top of the unpenalized step
    import optax

    from pottsmix.mixture import em_step
    from pottsmix.potts import l2_grad

    M, N = 2, 6
    params, Fs, alphas = make_mixture(M)
    seqs = jax.random.randint(jax.random.PRNGKey(1), (N, L), 0, K)
    samples = jax.random.randint(jax.random.PRNGKey(2), (M, 5, L), 0, K)
    weights = jnp.ones(N) / N
    opt = optax.sgd(1.0)

    def step(l2_h, l2_J):
        return em_step(
            seqs,
            weights,
            params,
            Fs,
            alphas,
            1.0,
            samples,
            opt.init(params),
            opt,
            gradient_batch_size=2,
            prob_batch_size=2,
            l2_h=l2_h,
            l2_J=l2_J,
        )[0]

    plain, penalized = step(0.0, 0.0), step(0.3, 0.7)
    penalty = l2_grad(params, 0.3, 0.7)
    for name in ("h", "J"):
        np.testing.assert_allclose(
            penalized[name], plain[name] - penalty[name], rtol=1e-5, atol=1e-6
        )
