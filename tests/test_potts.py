import importlib.util
import itertools

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from pottsmix.potts import (
    _compute_energy,
    _coupling_energy,
    _pair_order,
    _pairs_per_scan,
    compute_energy,
    compute_grad,
    make_multichain_sample_fn,
    make_replica_exchange_sample_fn,
    make_sample_fn,
    resolve_backend,
    symmetrize_J,
)

BATCH_SIZE = 4


def random_param(key, K, L, scale=0.5, states=True):
    key_h, key_J = jrandom.split(key)
    return {
        "h": jrandom.normal(key_h, (K, L)) * scale,
        "J": symmetrize_J(jrandom.normal(key_J, (K, K, L, L)) * scale, states),
    }


@pytest.mark.parametrize("states", [False, True])
def test_symmetrize_J(states):
    K, L = 3, 4
    J = symmetrize_J(jrandom.normal(jrandom.PRNGKey(0), (K, K, L, L)), states)

    np.testing.assert_allclose(J, J.transpose(1, 0, 3, 2), atol=1e-6)
    np.testing.assert_array_equal(J[:, :, jnp.arange(L), jnp.arange(L)], 0.0)
    state_gap = jnp.abs(J - J.transpose(1, 0, 2, 3)).max()
    assert (state_gap < 1e-6) == states
    ## a projection: J with the symmetry already is left as it is
    np.testing.assert_allclose(symmetrize_J(J, states), J, atol=1e-6)


@pytest.mark.parametrize("states", [False, True])
def test_energy_sums_couplings_of_pairs(states):
    K, L = 3, 4
    param = random_param(jrandom.PRNGKey(0), K, L, states=states)
    seq = jnp.array([2, 0, 1, 2])
    h, J = param["h"], param["J"]
    expected = sum(h[seq[i], i] for i in range(L)) + sum(
        J[seq[i], seq[j], i, j] for i in range(L) for j in range(i + 1, L)
    )
    np.testing.assert_allclose(_compute_energy(seq, param), expected, rtol=1e-5)


def test_compute_grad_keeps_J_symmetric_in_states():
    ## the gradient of the energy with J symmetrized in the states too, as before
    ## symmetric_states existed
    K, L, N = 3, 5, 6
    param = random_param(jrandom.PRNGKey(0), K, L)
    seqs = jrandom.randint(jrandom.PRNGKey(1), (N, L), 0, K)
    weights = jrandom.uniform(jrandom.PRNGKey(2), (N,))

    def weighted_energy(param):
        param = {"h": param["h"], "J": symmetrize_J(param["J"])}
        us = jax.vmap(_compute_energy, in_axes=(0, None))(seqs, param)
        return jnp.sum(weights * us)

    expected = jax.grad(weighted_energy)(param)
    grads = compute_grad(param, seqs, weights, BATCH_SIZE)
    for name in ("h", "J"):
        np.testing.assert_allclose(grads[name], expected[name], rtol=1e-5, atol=1e-6)
    J = grads["J"]
    np.testing.assert_allclose(J, J.transpose(1, 0, 2, 3), atol=1e-6)


## N below, equal to, and above BATCH_SIZE, including no sequences at all
@pytest.mark.parametrize("N", [0, 3, 4, 10])
def test_compute_energy_batching(N):
    K, L = 3, 5
    param = random_param(jrandom.PRNGKey(0), K, L)
    seqs = jrandom.randint(jrandom.PRNGKey(N), (N, L), 0, K)

    expected = jax.vmap(_compute_energy, in_axes=(0, None))(seqs, param)
    us = compute_energy(seqs, param, BATCH_SIZE)

    np.testing.assert_allclose(us, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("N", [0, 3, 4, 10])
def test_compute_grad_batching(N):
    K, L = 3, 5
    param = random_param(jrandom.PRNGKey(0), K, L)
    seqs = jrandom.randint(jrandom.PRNGKey(N), (N, L), 0, K)
    weights = jrandom.uniform(jrandom.PRNGKey(N + 100), (N,))

    ## weighted sum of per-sequence gradients, computed without batching
    per_seq = jax.vmap(jax.grad(_compute_energy, argnums=1), in_axes=(0, None))(
        seqs, param
    )
    expected = jax.tree_util.tree_map(
        lambda g: jnp.tensordot(weights, g, axes=1), per_seq
    )
    grads = compute_grad(param, seqs, weights, BATCH_SIZE, symmetric_states=False)

    for name in ("h", "J"):
        np.testing.assert_allclose(grads[name], expected[name], rtol=1e-5, atol=1e-6)


triton_only = pytest.mark.skipif(
    importlib.util.find_spec("jax_triton") is None or jax.default_backend() != "gpu",
    reason="the triton backend needs a GPU and jax-triton",
)
BACKENDS = ["jax", pytest.param("triton", marks=triton_only)]


def total_variation_to_exact(backend, K, L, num_scans, states=True):
    ## small enough to enumerate all K**L sequences and get exact probabilities
    param = random_param(jrandom.PRNGKey(1), K, L, scale=1.0, states=states)
    states = jnp.array(list(itertools.product(range(K), repeat=L)))
    exact = jax.nn.softmax(-compute_energy(states, param, BATCH_SIZE))
    assert exact.max() / exact.min() > 2, "distribution too flat for a useful test"

    sample_fn = make_sample_fn(num_scans=num_scans, burn_in_scans=100, backend=backend)
    samples = sample_fn(jrandom.PRNGKey(2), param, jnp.zeros(L, dtype=jnp.int32))

    ## index of each sample in the itertools.product order above
    state_idx = samples @ (K ** jnp.arange(L - 1, -1, -1))
    empirical = jnp.bincount(state_idx, length=K**L) / state_idx.shape[0]
    return 0.5 * jnp.abs(empirical - exact).sum()


## J not symmetric in the states tells J_ij(a, b) from J_ij(b, a), so it catches
## couplings read with their states swapped
@pytest.mark.parametrize("states", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_gibbs_sampler_matches_boltzmann(backend, states):
    tv = total_variation_to_exact(backend, K=2, L=3, num_scans=20000, states=states)
    assert tv < 0.02


@pytest.mark.parametrize("states", [False, True])
@triton_only
def test_triton_sampler_matches_boltzmann_with_21_states(states):
    ## K = 21 spreads the K x K block of pair states over the threads of the
    ## kernel, where a reshape-based argmax came back transposed
    tv = total_variation_to_exact("triton", K=21, L=2, num_scans=200000, states=states)
    assert tv < 0.05


@pytest.mark.parametrize("backend", BACKENDS)
def test_gibbs_sampler_keeps_sequence_dtype(backend):
    ## writing int32 samples into an int8 sequence warns now and will be an
    ## error in future JAX releases
    K, L = 3, 4
    param = random_param(jrandom.PRNGKey(0), K, L)
    init_seq = jnp.zeros(L, dtype=jnp.int8)

    samples = make_sample_fn(num_scans=2, burn_in_scans=1, backend=backend)(
        jrandom.PRNGKey(1), param, init_seq
    )

    assert samples.dtype == jnp.int8


@pytest.mark.parametrize("backend", BACKENDS)
def test_multichain_sampler_shape(backend):
    ## every scan of L = 5 sites updates 10 pairs; save_freq = 3 keeps 4 of them
    C, K, L = 3, 4, 5
    params = jax.vmap(lambda k: random_param(k, K, L))(
        jrandom.split(jrandom.PRNGKey(0), C)
    )
    sample_fn = make_multichain_sample_fn(
        num_scans=6, burn_in_scans=2, save_freq=3, backend=backend
    )
    samples = sample_fn(
        jrandom.split(jrandom.PRNGKey(1), C), params, jnp.zeros((C, L), dtype=jnp.int8)
    )

    assert samples.shape == (C, 6 * 4, L)
    assert samples.dtype == jnp.int8
    assert int(samples.max()) < K


@pytest.mark.parametrize("backend", BACKENDS)
def test_multichain_sampler_shape_with_chains_per_model(backend):
    M, n, K, L = 3, 4, 4, 5
    params = jax.vmap(lambda k: random_param(k, K, L))(
        jrandom.split(jrandom.PRNGKey(0), M)
    )
    sample_fn = make_multichain_sample_fn(
        num_scans=6, burn_in_scans=2, save_freq=3, backend=backend
    )
    samples = sample_fn(
        jrandom.split(jrandom.PRNGKey(1), M),
        params,
        jnp.zeros((M, n, L), dtype=jnp.int8),
    )

    assert samples.shape == (M, n, 6 * 4, L)
    assert samples.dtype == jnp.int8
    ## chains of the same model start alike but draw different samples
    assert not jnp.array_equal(samples[0, 0], samples[0, 1])


@pytest.mark.parametrize("backend", BACKENDS)
def test_chains_per_model_sample_their_own_model(backend):
    ## two different models, several chains each: the chains of model m, pooled,
    ## must match the exact distribution of model m and not that of the other
    M, n, K, L = 2, 8, 2, 3
    params = jax.vmap(lambda k: random_param(k, K, L, scale=1.0))(
        jrandom.split(jrandom.PRNGKey(3), M)
    )
    states = jnp.array(list(itertools.product(range(K), repeat=L)))
    exact = jax.vmap(lambda p: jax.nn.softmax(-compute_energy(states, p, BATCH_SIZE)))(
        params
    )
    assert 0.5 * jnp.abs(exact[0] - exact[1]).sum() > 0.1, "models too alike"

    sample_fn = make_multichain_sample_fn(
        num_scans=4000, burn_in_scans=100, backend=backend
    )
    samples = sample_fn(
        jrandom.split(jrandom.PRNGKey(4), M), params, jnp.zeros((M, n, L), jnp.int32)
    )

    state_idx = samples.reshape(M, -1, L) @ (K ** jnp.arange(L - 1, -1, -1))
    for m in range(M):
        empirical = jnp.bincount(state_idx[m], length=K**L) / state_idx.shape[1]
        assert 0.5 * jnp.abs(empirical - exact[m]).sum() < 0.02


def test_pair_order_matches_pairs_per_scan():
    ## the triton backend reads pairs as rows of the pair table; the order must
    ## be the one _pairs_per_scan gives for the same key
    L, num_scans = 7, 5
    key = jrandom.PRNGKey(5)
    table = jnp.stack(jnp.triu_indices(L, k=1), axis=-1)
    order = _pair_order(key, L * (L - 1) // 2, num_scans)
    np.testing.assert_array_equal(table[order], _pairs_per_scan(key, L, num_scans))


def test_coupling_energy_is_energy_without_fields():
    K, L = 4, 6
    param = random_param(jrandom.PRNGKey(6), K, L)
    seqs = jrandom.randint(jrandom.PRNGKey(7), (10, L), 0, K)
    e_h = jax.vmap(lambda x: param["h"][x, jnp.arange(L)].sum())(seqs)
    e_J = jax.vmap(_coupling_energy, in_axes=(None, 0))(param["J"], seqs)
    np.testing.assert_allclose(
        e_h + e_J, compute_energy(seqs, param, BATCH_SIZE), rtol=1e-5, atol=1e-5
    )


def exact_scaled(param, lam, K, L):
    ## exact distribution of exp(-(E_h + lam E_J)) over all K**L sequences
    states = jnp.array(list(itertools.product(range(K), repeat=L)))
    e_h = jax.vmap(lambda x: param["h"][x, jnp.arange(L)].sum())(states)
    e_J = jax.vmap(_coupling_energy, in_axes=(None, 0))(param["J"], states)
    return jax.nn.softmax(-(e_h + lam * e_J))


def histogram(seqs, K, L):
    idx = seqs.reshape(-1, L) @ (K ** jnp.arange(L - 1, -1, -1))
    return jnp.bincount(idx, length=K**L) / idx.shape[0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_replica_exchange_samples_every_rung(backend):
    ## many short ladders: the final sequences of rung r, pooled over the ladders,
    ## follow the model with its couplings scaled by lam_r, and the kept samples
    ## the model itself. Two models with different parameters, to catch mix-ups.
    M, n, K, L = 2, 4000, 2, 3
    lambdas = (1.0, 0.6, 0.2)
    params = jax.vmap(lambda k: random_param(k, K, L, scale=1.5))(
        jrandom.split(jrandom.PRNGKey(8), M)
    )
    sample_fn = make_replica_exchange_sample_fn(
        num_scans=20, lambdas=lambdas, burn_in_scans=20, backend=backend
    )
    init_seq = jnp.zeros((M, n, len(lambdas), L), jnp.int8)
    samples, final_seq, acceptance = sample_fn(jrandom.PRNGKey(9), params, init_seq)

    assert samples.shape == (M, n, 20 * 3, L) and samples.dtype == jnp.int8
    assert final_seq.shape == init_seq.shape
    assert acceptance.shape == (M, len(lambdas) - 1)
    assert bool(jnp.all((acceptance > 0) & (acceptance <= 1)))
    for m in range(M):
        param = jax.tree_util.tree_map(lambda x, m=m: x[m], params)
        for r, lam in enumerate(lambdas):
            tv = (
                0.5
                * jnp.abs(
                    histogram(final_seq[m, :, r], K, L) - exact_scaled(param, lam, K, L)
                ).sum()
            )
            assert tv < 0.03, (m, r, float(tv))
        tv = (
            0.5
            * jnp.abs(
                histogram(samples[m], K, L) - exact_scaled(param, 1.0, K, L)
            ).sum()
        )
        assert tv < 0.02, (m, float(tv))


def test_resolve_backend():
    assert resolve_backend("jax") == "jax"
    assert resolve_backend("auto") in ("jax", "triton")
    with pytest.raises(ValueError):
        resolve_backend("numpy")


def test_zero_sum_gauge_keeps_energy_differences():
    from pottsmix.potts import compute_energy, symmetrize_J, zero_sum_gauge

    rng = np.random.default_rng(0)
    K, L = 4, 5
    params = {
        "h": jnp.asarray(rng.normal(size=(K, L))),
        "J": symmetrize_J(jnp.asarray(rng.normal(size=(K, K, L, L)))),
    }
    gauged = zero_sum_gauge(params)
    seqs = jnp.asarray(rng.integers(0, K, size=(50, L)))
    diff = compute_energy(seqs, gauged, 16) - compute_energy(seqs, params, 16)
    assert np.allclose(diff, diff[0], atol=1e-5)
    np.testing.assert_allclose(gauged["h"].mean(0), 0, atol=1e-6)
    np.testing.assert_allclose(gauged["J"].mean(0), 0, atol=1e-6)
    np.testing.assert_allclose(gauged["J"].mean(1), 0, atol=1e-6)
