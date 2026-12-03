"""Potts models: energies, gradients, and Gibbs sampling.

A Potts model of sequences x = (x_0, ..., x_{L-1}) of L sites, each in one of K
states, has the parameters ``{"h": h, "J": J}``:

- ``h``, shape (K, L): the fields. h[a, i], written h_i(a) in the comments, is
  the energy of state a at site i.
- ``J``, shape (K, K, L, L): the couplings. J[a, b, i, j], written J_ij(a, b),
  is the energy of state a at site i together with state b at site j.

A sequence has the energy

    E(x) = sum_i h_i(x_i) + sum_{i<j} J_ij(x_i, x_j)

and the probability p(x) = exp(-E(x)) / Z. J is stored in full, with both
J[:, :, i, j] and J[:, :, j, i] for every pair, which hold the same couplings:
J[a, b, i, j] = J[b, a, j, i], with zero self-couplings J[:, :, i, i]
(symmetrize_J). J can also be kept symmetric in the states, J[a, b, i, j] =
J[b, a, i, j], so that J_ij(a, b) = J_ij(b, a), with half as many couplings per
pair of sites (symmetrize_J with ``states=True``). For protein MSAs K = 21: state
0 is the gap and states 1-20 the amino acids (pottsmix.msa.aa2int).

Several models, such as the components of a mixture, are stacked along a
leading axis of length M: h of shape (M, K, L) and J of shape (M, K, K, L, L).
"""

import importlib.util
from functools import partial

import jax
import jax.numpy as jnp
import jax.random as jrandom
import jax.tree_util as jtu
import numpy as np


def symmetrize_J(J, states=True):
    """Symmetrize the couplings J and set the self-couplings to zero.

    Averages J with its transpose in both the states and the sites, so that
    J[a, b, i, j] = J[b, a, j, i], and zeroes J[:, :, i, i]. With ``states``,
    also averages it with its transpose in the states alone, so that also
    J[a, b, i, j] = J[b, a, i, j]. Either is a projection: a J that already has
    the symmetry is left as it is.

    Parameters
    ----------
    J : jnp.ndarray
        Couplings of shape (K, K, L, L).
    states : bool
        Also make J symmetric in the states.

    Returns
    -------
    jnp.ndarray
        Symmetrized couplings of shape (K, K, L, L).
    """

    K, _, L, _ = J.shape
    mask_J = np.ones((K, K, L, L), dtype=bool)
    mask_J[:, :, range(L), range(L)] = False

    J = jnp.where(mask_J, J, 0.0)
    J = 0.5 * (J + jnp.transpose(J, (1, 0, 3, 2)))
    if states:
        J = 0.5 * (J + jnp.transpose(J, (1, 0, 2, 3)))

    return J


def flatten_J(J, states=True):
    """Flatten the couplings J to a 1D array of their distinct entries.

    Keeps J[a, b, i, j] for the pairs of sites i < j and all pairs of states
    (a, b), or, with ``states``, the pairs of states a <= b: the entries that
    determine a J symmetrized by ``symmetrize_J`` with the same ``states``.

    Parameters
    ----------
    J : jnp.ndarray
        Symmetrized couplings of shape (K, K, L, L).
    states : bool
        J is symmetric in the states.

    Returns
    -------
    jnp.ndarray
        The distinct couplings, of shape (K (K + 1) / 2 * L (L - 1) / 2,), or
        (K K * L (L - 1) / 2,) without ``states``.
    """

    K, _, L, _ = J.shape
    idx = jnp.triu_indices(L, k=1)
    J = J[:, :, idx[0], idx[1]]
    if states:
        idx = jnp.triu_indices(K, k=0)
        J = J[idx[0], idx[1], :]

    return J.flatten()


## ── Gibbs sampling ───────────────────────────────────────────────────────────
##
## A block Gibbs sampler: every scan updates all L(L-1)/2 pairs of sites once, in a
## fresh random order, each update resampling the two sites (i, j) of a pair jointly
## from their conditional distribution given the rest of the sequence. That
## distribution is built from the local fields of the two sites,
##
##     f_i(a) = h_i(a) + sum_{k != i, j} J_ik(a, x_k),
##     f_j(b) = h_j(b) + sum_{k != i, j} J_jk(b, x_k),
##
## as log p(a, b | rest) = -(f_i(a) + f_j(b) + J_ij(a, b)) + const, O(K L) work per
## update. J is assumed symmetrized with zero self-couplings (symmetrize_J).
##
## Two backends run the same algorithm:
##   * "jax": plain JAX, one lax.scan step per update;
##   * "triton": one Triton kernel launch per call, which loops over all updates
##     with the sequence in registers, so an update costs no kernel launch. Several
##     times faster on a GPU; needs the optional jax-triton dependency
##     (pip install "pottsmix[triton]").
## "auto" picks "triton" when jax-triton is installed and JAX runs on a GPU.


def resolve_backend(backend="auto"):
    """The sampler backend that ``backend`` stands for.

    Parameters
    ----------
    backend : str
        "auto", "jax" or "triton". "auto" picks "triton" when jax-triton is
        installed and JAX runs on a GPU, and "jax" otherwise.

    Returns
    -------
    str
        "jax" or "triton".

    Raises
    ------
    RuntimeError
        If ``backend`` is "triton" without a GPU or jax-triton.
    ValueError
        If ``backend`` is none of "auto", "jax" and "triton".
    """
    triton_ok = (
        importlib.util.find_spec("jax_triton") is not None
        and jax.default_backend() == "gpu"
    )
    if backend == "auto":
        return "triton" if triton_ok else "jax"
    if backend == "triton" and not triton_ok:
        raise RuntimeError(
            'the "triton" sampler backend needs a GPU and jax-triton '
            '(pip install "pottsmix[triton]")'
        )
    if backend not in ("jax", "triton"):
        raise ValueError(f'backend must be "auto", "jax" or "triton", got {backend!r}')
    return backend


## -- JAX backend


def _pairs_per_scan(key, L, num_scans):
    """Random order of all pairs (i < j) for each scan, shape (num_scans, P, 2)."""
    pairs = jnp.stack(jnp.triu_indices(L, k=1), axis=-1).astype(jnp.int32)
    keys = jrandom.split(key, num_scans)
    return jax.vmap(lambda k: jrandom.permutation(k, pairs, axis=0))(keys)


def _pair_update(key, seq, h, J, pair):
    """Resample sites pair[0] and pair[1] of seq from their conditional distribution."""
    i, j = pair[0], pair[1]
    K = h.shape[0]
    sites = jnp.arange(seq.shape[0])
    ## J_ik(a, x_k) summed over all k, minus k = j (k = i is zero)
    f_i = h[:, i] + J[:, seq, i, sites].sum(-1) - J[:, seq[j], i, j]
    f_j = h[:, j] + J[:, seq, j, sites].sum(-1) - J[:, seq[i], j, i]
    logits = -(f_i[:, None] + f_j[None, :] + J[:, :, i, j])
    idx = jrandom.categorical(key, logits.reshape(-1))
    seq = seq.at[i].set((idx // K).astype(seq.dtype))
    return seq.at[j].set((idx % K).astype(seq.dtype))


def _gibbs_scan(seq, inputs, h, J, save_freq):
    """One scan: update the pairs of ``inputs = (key, pairs)`` in order.

    Takes the (carry, x) arguments of a lax.scan body. Returns the final sequence
    and the sequence after every ``save_freq``-th update; ``save_freq`` must be a
    Python int, since it slices the updates.
    """
    key, pairs = inputs

    def step(seq, key_pair):
        seq = _pair_update(key_pair[0], seq, h, J, key_pair[1])
        return seq, seq

    keys = jrandom.split(key, pairs.shape[0])
    seq, samples = jax.lax.scan(step, seq, (keys, pairs))
    return seq, samples[::save_freq]


def _make_sample_fn_jax(num_scans, burn_in_scans, save_freq):
    @jax.jit
    def sample_fn(key, param, init_seq):
        L = init_seq.shape[-1]
        num_total = burn_in_scans + num_scans
        key_order, key_steps = jrandom.split(key)
        orders = _pairs_per_scan(key_order, L, num_total)
        scan_keys = jrandom.split(key_steps, num_total)
        one_scan = partial(_gibbs_scan, h=param["h"], J=param["J"], save_freq=save_freq)

        seq = init_seq
        if burn_in_scans > 0:
            seq, _ = jax.lax.scan(
                one_scan, seq, (scan_keys[:burn_in_scans], orders[:burn_in_scans])
            )
        _, samples = jax.lax.scan(
            one_scan, seq, (scan_keys[burn_in_scans:], orders[burn_in_scans:])
        )
        return samples.reshape(-1, L)

    return sample_fn


## -- Triton backend
##
## The inputs of the kernel in _triton_kernels.py, and its launch. The kernel runs a
## batch of chains in one launch, one program per chain, so the functions here work
## on C = M n chains: n chains for each of M models. A single chain is a batch of
## one (M = n = 1); make_sample_fn adds and removes the batch axis. The JAX backend
## is the other way around: it samples one chain, and make_multichain_sample_fn
## vmaps it over the chains.


def _pair_order(key, P, num_scans):
    """Random order of the P pairs for each scan, as rows of the pair table.

    P = L (L - 1) / 2 is the number of pairs of sites i < j, the updates of a scan.
    Shape (num_scans, P); row s gives the same order as ``_pairs_per_scan``.

    This is the order of one chain: every chain visits the pairs in its own random
    order, and ``_triton_gibbs`` calls this function once per chain and passes all
    the orders to the kernel together, as one (C, T) array for C chains of T
    updates each. With many chains this is the kernel's largest input, so it holds
    the row of each pair in one shared (P, 2) table rather than the pair itself:
    one int32 per update instead of two, which saves half the memory.
    """
    keys = jrandom.split(key, num_scans)
    return jax.vmap(lambda k: jrandom.permutation(k, P).astype(jnp.int32))(keys)


def _triton_inputs(J, h):
    """J and h of M models in the layout of the kernel: Jt[m, i, k, b, a] =
    J[m, a, b, i, k] and hT[m, i, a] = h[m, a, i], float32.

    The state axis moves last so that the values the kernel reads together sit
    next to each other in memory. For the local field of site i, the kernel needs
    J_ik(a, x_k) for every state a of site i at a fixed site k and state x_k: in
    the layout of J, (K, K, L, L), these K values lie K L**2 floats apart, one
    read each; in Jt they are Jt[i, k, x_k, 0:K], one contiguous read. Likewise
    h_i(a) for every a is hT[i, 0:K]. The kernel computes in float32, which also
    halves the memory it reads when J is float64.
    """
    return (
        jnp.transpose(J, (0, 3, 4, 2, 1)).astype(jnp.float32),
        jnp.transpose(h, (0, 2, 1)).astype(jnp.float32),
    )


def _triton_gibbs(Jt, hT, seq, keys, lam, num_scans, burn_in_scans, save_freq):
    """Run C = M n chains of the M models of (Jt, hT) in one kernel launch.

    seq (C, L) holds the start of each chain and keys (C, 2) its key; chain c
    samples model c // n with its couplings scaled by lam[c], that is
    exp(-(E_h(x) + lam[c] E_J(x))). Returns the kept sequences,
    (C, num_scans * n_per_scan, L), and the last sequence of each chain, (C, L),
    both int32.

    lam is for replica exchange: there, each chain is one replica of a ladder,
    and the replicas of a ladder sample the same model with their couplings
    scaled from 1 down (see the Replica exchange section). Scaling inside the
    kernel lets every replica read its model's J: a scaled copy of J per replica
    would multiply the memory of J by the number of replicas, and the replicas of
    a model, reading the same J, share it in the GPU's cache. Plain sampling
    passes lam = 1 for every chain.
    """
    import jax_triton as jt

    from pottsmix._triton_kernels import gibbs_kernel

    M, L, K = hT.shape  ## models, sites, states per site
    C = seq.shape[0]  ## chains, n = C // M per model
    P = L * (L - 1) // 2  ## pairs of sites i < j: the updates of one scan
    n_per_scan = -(-P // save_freq)  ## sequences kept per scan, ceil(P / save_freq)
    T = (burn_in_scans + num_scans) * P  ## updates per chain, burn-in included

    def chain_inputs(key):
        key_order, key_seed = jrandom.split(key)
        order = _pair_order(key_order, P, burn_in_scans + num_scans)
        ## seed + t must stay within int32 for every update t
        seed = jrandom.randint(key_seed, (), 0, 2**31 - 1 - T, dtype=jnp.int32)
        return order.reshape(T), seed

    order, seeds = jax.vmap(chain_inputs)(keys)
    table = jnp.stack(jnp.triu_indices(L, k=1), axis=-1).astype(jnp.int32)
    return jt.triton_call(
        Jt,
        hT,
        seq.astype(jnp.int32),
        table,
        order,
        seeds,
        lam.astype(jnp.float32),
        kernel=gibbs_kernel,
        out_type=[
            jax.ShapeDtypeStruct((C, num_scans * n_per_scan, L), jnp.int32),
            jax.ShapeDtypeStruct((C, L), jnp.int32),
        ],
        grid=(C,),
        n_chains=C // M,
        L=L,
        K=K,
        T=T,
        P=P,
        T_burn=burn_in_scans * P,
        save_freq=save_freq,
        n_per_scan=n_per_scan,
        BLOCK_L=1 << (L - 1).bit_length(),
        BLOCK_K=1 << (K - 1).bit_length(),
        num_warps=4,
    )


def _make_multichain_sample_fn_triton(num_scans, burn_in_scans, save_freq):
    @jax.jit
    def sample_fn(keys, params, init_seq):
        M, _, L = params["h"].shape
        ## init_seq (M, L): one chain per model; (M, n, L): n chains per model
        n_chains = 1 if init_seq.ndim == 2 else init_seq.shape[1]
        if init_seq.ndim == 3:
            keys = jax.vmap(lambda k: jrandom.split(k, n_chains))(keys)
        C = M * n_chains
        Jt, hT = _triton_inputs(params["J"], params["h"])
        samples, _ = _triton_gibbs(
            Jt,
            hT,
            init_seq.reshape(C, L),
            keys.reshape(C, -1),
            jnp.ones(C),
            num_scans,
            burn_in_scans,
            save_freq,
        )
        samples = samples.reshape(init_seq.shape[:-1] + samples.shape[1:])
        return samples.astype(init_seq.dtype)

    return sample_fn


## -- Samplers


def make_sample_fn(num_scans, burn_in_scans=10, save_freq=1, backend="auto"):
    """Make a Gibbs sampler of one Potts model.

    The sampler runs ``burn_in_scans`` discarded scans from ``init_seq``, then
    ``num_scans`` scans, and keeps the sequence after every ``save_freq``-th pair
    update of each scan.

    Parameters
    ----------
    num_scans : int
        Number of scans whose sequences are kept.
    burn_in_scans : int
        Number of scans discarded first.
    save_freq : int
        Keep the sequence after every ``save_freq``-th pair update.
    backend : str
        "auto", "jax" or "triton" (see ``resolve_backend``).

    Returns
    -------
    callable
        ``sample_fn(key, param, init_seq)``, with a key, the parameters of one
        model and the starting sequence of shape (L,). It returns the kept
        sequences, of shape (num_saved, L) and the dtype of ``init_seq``.
    """
    if resolve_backend(backend) == "jax":
        return _make_sample_fn_jax(num_scans, burn_in_scans, save_freq)

    multichain = _make_multichain_sample_fn_triton(num_scans, burn_in_scans, save_freq)

    def sample_fn(key, param, init_seq):
        params = jtu.tree_map(lambda x: x[None], param)
        return multichain(key[None], params, init_seq[None])[0]

    return sample_fn


def make_multichain_sample_fn(num_scans, burn_in_scans=10, save_freq=1, backend="auto"):
    """Make Gibbs samplers of M Potts models, with one or more chains each.

    Every chain runs as in ``make_sample_fn``, independently of the others. The
    shape of ``init_seq``, the starting sequence of every chain, sets the number
    of chains per model: with init_seq (M, L) each model runs one chain; with
    init_seq (M, n, L) each model runs n chains, started from init_seq[m, 0], ...,
    init_seq[m, n - 1] with keys split from keys[m]. The "jax" backend vmaps
    ``make_sample_fn`` and keeps the inputs' sharding; the "triton" backend runs
    all chains in one kernel launch, so its inputs should sit on one GPU, and the
    chains of a model share its parameters.

    Parameters
    ----------
    num_scans : int
        Number of scans whose sequences are kept.
    burn_in_scans : int
        Number of scans discarded first.
    save_freq : int
        Keep the sequence after every ``save_freq``-th pair update.
    backend : str
        "auto", "jax" or "triton" (see ``resolve_backend``).

    Returns
    -------
    callable
        ``multichain_sample_fn(keys, params, init_seq)``, with keys of shape
        (M, 2), params with a leading axis of length M, and init_seq of shape
        (M, L) or (M, n, L). It returns the kept sequences, of shape
        (M, num_saved, L) or (M, n, num_saved, L) and the dtype of init_seq.
    """
    if resolve_backend(backend) == "triton":
        return _make_multichain_sample_fn_triton(num_scans, burn_in_scans, save_freq)

    sample_fn = _make_sample_fn_jax(num_scans, burn_in_scans, save_freq)

    def multichain_sample_fn(keys, params, init_seq):
        if init_seq.ndim == 2:
            return jax.vmap(sample_fn)(keys, params, init_seq)

        def chains(key, param, seqs):
            chain_keys = jrandom.split(key, seqs.shape[0])
            return jax.vmap(sample_fn, in_axes=(0, None, 0))(chain_keys, param, seqs)

        return jax.vmap(chains)(keys, params, init_seq)

    return multichain_sample_fn


## -- Replica exchange
##
## Each chain of a model is a ladder of R replicas. Replica r samples
##
##     p_r(x) ∝ exp(-(E_h(x) + lam_r E_J(x))),
##
## the model with its couplings scaled by lam_r, where E_h(x) = sum_i h_i(x_i) and
## E_J(x) = sum_{i<k} J_ik(x_i, x_k); lam_0 = 1 is the model itself and smaller
## lam flatten it, down to independent sites at lam = 0, so the replicas at small
## lam move between the modes of the model easily. Every few scans, neighboring
## replicas r and r + 1 swap sequences with probability
##
##     min(1, exp((lam_r - lam_{r+1}) (E_J(x_r) - E_J(x_{r+1})))),
##
## which keeps every p_r invariant; the fields E_h cancel. Swaps alternate between
## the even pairs (0, 1), (2, 3), ... and the odd pairs (1, 2), (3, 4), ... (the
## deterministic even-odd scheme), so a sequence can travel along the ladder
## without stepping back and forth.


def _coupling_energy(J, seq):
    """E_J(x) = sum_{i<k} J_ik(x_i, x_k) of seq (L,) under J (K, K, L, L)."""
    L = seq.shape[0]
    sites = jnp.arange(L)
    pair_J = J[seq[:, None], seq[None, :], sites[:, None], sites[None, :]]
    return 0.5 * jnp.sum(jnp.where(sites[:, None] != sites[None, :], pair_J, 0.0))


def _swap_neighbors(key, seq, energy, lam, parity):
    """One round of swaps between replica pairs (r, r + 1) with r % 2 == parity.

    seq (..., R, L) and energy (..., R) are the sequences and their E_J along the
    ladder lam (R,). Returns the new sequences and, for each pair, whether it was
    attempted and whether it swapped.
    """
    R = lam.shape[0]
    pair = jnp.arange(R - 1)
    log_acc = (lam[:-1] - lam[1:]) * (energy[..., :-1] - energy[..., 1:])
    attempted = jnp.broadcast_to(pair % 2 == parity, log_acc.shape)
    u = jrandom.uniform(key, log_acc.shape)
    swapped = attempted & (jnp.log(u) < log_acc)
    ## replica r takes the sequence of r + 1 if pair r swapped, of r - 1 if pair
    ## r - 1 swapped; the attempted pairs do not overlap
    no = jnp.zeros(swapped.shape[:-1] + (1,), dtype=bool)
    up = jnp.concatenate([swapped, no], axis=-1)
    down = jnp.concatenate([no, swapped], axis=-1)
    src = jnp.arange(R) + up.astype(jnp.int32) - down.astype(jnp.int32)
    seq = jnp.take_along_axis(seq, src[..., None], axis=-2)
    return seq, attempted, swapped


def make_replica_exchange_sample_fn(
    num_scans,
    lambdas,
    burn_in_scans=10,
    save_freq=1,
    exchange_every=1,
    backend="auto",
):
    """Make replica-exchange Gibbs samplers of M Potts models, with ladders over
    the scale of the couplings J.

    Each model runs n ladders of R replicas. Every ``exchange_every`` scans,
    neighboring replicas try to swap their sequences. After ``burn_in_scans``
    discarded scans, the sampler runs ``num_scans`` scans and keeps the sequence
    of the lam = 1 replica of every ladder after every ``save_freq``-th pair
    update of each scan.

    Parameters
    ----------
    num_scans : int
        Number of scans whose sequences are kept; a multiple of
        ``exchange_every``.
    lambdas : sequence of float
        The ladder of R coupling scales, from lambdas[0] = 1 (the model) down.
    burn_in_scans : int
        Number of scans discarded first; a multiple of ``exchange_every``.
    save_freq : int
        Keep the sequence after every ``save_freq``-th pair update.
    exchange_every : int
        Number of scans between rounds of swaps.
    backend : str
        "auto", "jax" or "triton" (see ``resolve_backend``).

    Returns
    -------
    callable
        ``sample_fn(key, params, init_seq)``, with one key for all chains,
        params with a leading axis of length M, and init_seq of shape
        (M, n, R, L), the start of every replica. It returns

        - samples (M, n, num_saved, L): the kept sequences, from the model
          itself, in the dtype of init_seq;
        - final_seq (M, n, R, L): the last sequence of every replica, to
          continue from;
        - acceptance (M, R - 1): the fraction of attempted swaps between
          replicas r and r + 1 that were accepted, over all ladders of the model.
    """
    lambdas = tuple(float(x) for x in lambdas)
    if lambdas[0] != 1.0:
        raise ValueError(f"lambdas must start at 1, got {lambdas[0]}")
    if burn_in_scans % exchange_every or num_scans % exchange_every:
        raise ValueError(
            "burn_in_scans and num_scans must be multiples of exchange_every"
        )
    backend = resolve_backend(backend)
    R = len(lambdas)
    lam = jnp.array(lambdas)

    @jax.jit
    def sample_fn(key, params, init_seq):
        h, J = params["h"], params["J"]
        M, n, _, L = init_seq.shape
        C = M * n * R
        lam_c = jnp.tile(lam, M * n)  ## the scale of every chain, in replica order
        if backend == "triton":
            Jt, hT = _triton_inputs(J, h)

            def gibbs(key, seq):
                keys_c = jrandom.split(key, C)
                saved, final = _triton_gibbs(
                    Jt,
                    hT,
                    seq.reshape(C, L),
                    keys_c,
                    lam_c,
                    exchange_every,
                    0,
                    save_freq,
                )
                return saved.reshape(M, n, R, -1, L), final.reshape(M, n, R, L)

        else:

            def chain(key, h_m, J_m, lam_r, seq):
                key_order, key_steps = jrandom.split(key)
                orders = _pairs_per_scan(key_order, L, exchange_every)
                scan_keys = jrandom.split(key_steps, exchange_every)
                one_scan = partial(
                    _gibbs_scan, h=h_m, J=lam_r * J_m, save_freq=save_freq
                )
                final, saved = jax.lax.scan(one_scan, seq, (scan_keys, orders))
                return saved.reshape(-1, L), final

            def gibbs(key, seq):
                keys_c = jrandom.split(key, C).reshape(M, n, R, -1)
                over_r = jax.vmap(chain, in_axes=(0, None, None, 0, 0))
                over_n = jax.vmap(over_r, in_axes=(0, None, None, None, 0))
                over_m = jax.vmap(over_n, in_axes=(0, 0, 0, None, 0))
                return over_m(keys_c, h, J, lam, seq)

        energy_fn = jax.vmap(
            jax.vmap(jax.vmap(_coupling_energy, in_axes=(None, 0)), in_axes=(None, 0))
        )

        def segment(carry, inputs):
            seq, attempts, accepts = carry
            key, parity = inputs
            key_gibbs, key_swap = jrandom.split(key)
            saved, seq = gibbs(key_gibbs, seq)
            seq = seq.astype(init_seq.dtype)
            energy = energy_fn(J, seq)
            seq, attempted, swapped = _swap_neighbors(
                key_swap, seq, energy, lam, parity
            )
            attempts = attempts + attempted.sum(1)
            accepts = accepts + swapped.sum(1)
            return (seq, attempts, accepts), saved[:, :, 0].astype(init_seq.dtype)

        def run(carry, key, num_segments, first):
            keys_s = jrandom.split(key, num_segments)
            parity = (first + jnp.arange(num_segments)) % 2
            return jax.lax.scan(segment, carry, (keys_s, parity))

        key_burn, key_main = jrandom.split(key)
        zeros = jnp.zeros((M, R - 1))
        carry = (init_seq, zeros, zeros)
        n_burn = burn_in_scans // exchange_every
        n_main = num_scans // exchange_every
        if n_burn > 0:
            carry, _ = run(carry, key_burn, n_burn, 0)
        carry = (carry[0], zeros, zeros)
        (seq, attempts, accepts), saved = run(carry, key_main, n_main, n_burn)
        ## saved (n_main, M, n, per_segment, L) -> (M, n, num_saved, L)
        samples = jnp.moveaxis(saved, 0, 2).reshape(M, n, -1, L)
        acceptance = accepts / jnp.maximum(attempts, 1)
        return samples, seq, acceptance

    return sample_fn


## ── Energies, gradients and likelihoods ──────────────────────────────────────


def _compute_energy(seq, param):
    """E(x) of one sequence seq (L,) under param, with J symmetrized first.

    Only the symmetry of every Potts model, J[a, b, i, j] = J[b, a, j, i], is
    imposed, so that the gradient of E with respect to J has it too and keeps
    training in the models that have it; compute_grad imposes the symmetry in the
    states.
    """

    h = param["h"]
    J = param["J"]

    L = h.shape[1]
    J = symmetrize_J(J, states=False)

    u = jnp.sum(h[seq, jnp.arange(L)]) + 0.5 * jnp.sum(
        J[seq, :, jnp.arange(L)][:, seq, jnp.arange(L)]
    )

    return u


@partial(jax.jit, static_argnames=("batch_size",))
def compute_energy(seqs, param, batch_size):
    """Compute the energies of sequences under a Potts model.

    It processes the sequences in batches to save memory.

    Parameters
    ----------
    seqs : jnp.ndarray
        Integer-encoded sequences of shape (N, L).
    param : dict
        Potts model parameters with 'h' of shape (K, L) and 'J' of shape
        (K, K, L, L).
    batch_size : int
        Number of sequences to process per batch.

    Returns
    -------
    jnp.ndarray
        Energies E(x) of shape (N,).
    """

    us = jax.lax.map(
        lambda seq: _compute_energy(seq, param), seqs, batch_size=batch_size
    )

    return us


@partial(jax.jit, static_argnames=("batch_size", "symmetric_states"))
def compute_grad(param, seqs, weights, batch_size, symmetric_states=True):
    """Compute the gradient of a weighted sum of energies with respect to the
    parameters of a Potts model.

    It processes the sequences in batches to save memory.

    Parameters
    ----------
    param : dict
        Potts model parameters with 'h' of shape (K, L) and 'J' of shape
        (K, K, L, L).
    seqs : jnp.ndarray
        Integer-encoded sequences of shape (N, L).
    weights : jnp.ndarray
        Weights of the sequences, of shape (N,).
    batch_size : int
        Number of sequences to process per batch.
    symmetric_states : bool
        Make the gradient of J symmetric in the states too (``symmetrize_J``), so
        that a gradient step keeps J symmetric in the states.

    Returns
    -------
    dict
        Gradient of sum_n weights[n] * E(seqs[n]), with 'h' and 'J' of the
        shapes of ``param``.
    """

    ## the gradient of the weighted sum of energies is the weighted sum of
    ## per-sequence gradients; differentiating through lax.map accumulates it
    ## batch by batch instead of materializing one gradient per sequence
    def weighted_energy(param):
        us = jax.lax.map(
            lambda seq: _compute_energy(seq, param), seqs, batch_size=batch_size
        )
        return jnp.sum(weights * us)

    grads = jax.grad(weighted_energy)(param)
    if symmetric_states:
        grads["J"] = symmetrize_J(grads["J"])

    return grads


def l2_grad(param, l2_h, l2_J):
    """Compute the gradient of the L2 penalty
    l2_h * sum h**2 + l2_J * sum_{i<j} ||J_ij||**2.

    J is stored in full, (K, K, L, L), with J[:, :, i, j] and its transpose
    J[:, :, j, i] for every pair, so the penalty on the pairs i < j is
    l2_J / 2 times the sum over all stored entries; J is assumed to hold the same
    couplings in both (symmetrize_J).

    Parameters
    ----------
    param : dict
        Potts model parameters, 'h' and 'J', of one model or of a stack of
        models along a leading axis.
    l2_h : float
        Strength of the penalty on the fields.
    l2_J : float
        Strength of the penalty on the couplings.

    Returns
    -------
    dict
        The gradient, with 'h' and 'J' of the shapes of ``param``.
    """
    return {"h": 2.0 * l2_h * param["h"], "J": l2_J * param["J"]}


def compute_log_likelihood(
    seqs: jnp.ndarray,
    param: dict,
    F: float,
    batch_size: int,
):
    """Compute the log-likelihoods of sequences under a Potts model,
    log p(x) = F - E(x).

    Parameters
    ----------
    seqs : jnp.ndarray
        Integer-encoded sequences of shape (N, L).
    param : dict
        Potts model parameters with 'h' of shape (K, L) and 'J' of shape
        (K, K, L, L).
    F : float
        Free energy of the model, F = -log Z.
    batch_size : int
        Number of sequences to process per batch.

    Returns
    -------
    jnp.ndarray
        Log-likelihoods of shape (N,).
    """
    u = compute_energy(seqs, param, batch_size)
    ll = F - u
    return ll


def compute_log_likelihood_change(
    seqs: jnp.ndarray,
    param1: dict,
    param2: dict,
    F1: float,
    F2: float,
    batch_size: int,
) -> jnp.ndarray:
    """Compute the change in log-likelihood of sequences from param1 to param2.

    Parameters
    ----------
    seqs : jnp.ndarray
        Integer-encoded sequences of shape (N, L).
    param1 : dict
        Initial Potts model parameters.
    param2 : dict
        Updated Potts model parameters.
    F1 : float
        Free energy of the initial model.
    F2 : float
        Free energy of the updated model.
    batch_size : int
        Number of sequences to process per batch.

    Returns
    -------
    jnp.ndarray
        Change in log-likelihood of shape (N,): ll(param2) - ll(param1).
    """
    ll1 = compute_log_likelihood(seqs, param1, F1, batch_size)
    ll2 = compute_log_likelihood(seqs, param2, F2, batch_size)
    ll_change = ll2 - ll1
    return ll_change


def zero_sum_gauge(params):
    """Move the parameters of a Potts model to the zero-sum gauge.

    The energy is unchanged, up to a constant, when a site-only part of a coupling
    block J_ij is moved into the fields of that site, or a constant is added to the
    fields of a site, so h and J are not determined by the distribution alone. In the
    zero-sum gauge every coupling block averages to zero over either state and the
    fields of every site average to zero:

        J'_ij(a, b) = J_ij(a, b) - J_ij(a, .) - J_ij(., b) + J_ij(., .)
        h'_i(a) = h_i(a) - h_i(.) + sum_{j != i} [J_ij(a, .) - J_ij(., .)]

    where a dot is the mean over the K states. Parameters of two models are compared
    in this gauge.

    Parameters
    ----------
    params : dict
        Potts model parameters with 'h' of shape (K, L) and symmetrized 'J' of shape
        (K, K, L, L), J[a, b, i, j] = J[b, a, j, i], and J[:, :, i, i] = 0.

    Returns
    -------
    dict
        The parameters in the zero-sum gauge, of the same shapes. The energy of every
        sequence changes by the same constant.
    """
    h = jnp.asarray(params["h"])
    J = jnp.asarray(params["J"])
    L = h.shape[1]
    diag = jnp.eye(L, dtype=bool)
    J = jnp.where(diag[None, None], 0.0, J)
    Ja = J.mean(axis=1, keepdims=True)  ## mean over the state of site j
    Jb = J.mean(axis=0, keepdims=True)  ## mean over the state of site i
    Jab = J.mean(axis=(0, 1), keepdims=True)
    Jg = jnp.where(diag[None, None], 0.0, J - Ja - Jb + Jab)
    hg = h - h.mean(axis=0, keepdims=True) + (Ja - Jab)[:, 0].sum(axis=2)
    return {"h": hg, "J": Jg}


def compute_pearsonr(param1, param2, states=True, gauge=True):
    """Compute the Pearson correlations between the parameters of two Potts
    models, by default in the zero-sum gauge (``zero_sum_gauge``).

    Parameters
    ----------
    param1, param2 : dict
        Potts model parameters with 'h' of shape (K, L) and symmetrized 'J' of
        shape (K, K, L, L).
    states : bool
        The J are symmetric in the states (see ``flatten_J``).
    gauge : bool
        Move both models to the zero-sum gauge first.

    Returns
    -------
    tuple of float
        The correlation of the fields h and the correlation of the distinct
        couplings J (see ``flatten_J``).
    """
    if gauge:
        param1, param2 = zero_sum_gauge(param1), zero_sum_gauge(param2)
    h = param1["h"].flatten()
    hp = param2["h"].flatten()
    rh = jnp.corrcoef(h, hp)[0, 1]

    J = flatten_J(param1["J"], states)
    Jp = flatten_J(param2["J"], states)
    rJ = jnp.corrcoef(J, Jp)[0, 1]

    return rh, rJ
