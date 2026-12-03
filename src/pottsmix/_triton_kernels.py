"""Triton kernels of pottsmix, imported only when a Triton backend is used.

This module imports triton at the top, so pottsmix imports it lazily, from the
functions that need a kernel; Python then keeps the module, and each kernel is
defined and compiled once. Needs the optional jax-triton dependency
(pip install "pottsmix[triton]").
"""

import triton
import triton.language as tl


@triton.jit
def gibbs_kernel(
    Jt_ptr,  ## (M, L, L, K, K) float32: Jt[m, i, k, b, a] = J[m, a, b, i, k]
    hT_ptr,  ## (M, L, K) float32: hT[m, i, a] = h[m, a, i]
    seq_ptr,  ## (C, L) int32: initial sequence of each chain
    table_ptr,  ## (P, 2) int32: the sites (i, j) of every pair, i < j
    order_ptr,  ## (C, T) int32: the pair, a row of the table, of every update
    seed_ptr,  ## (C,) int32: RNG seed of each chain
    lam_ptr,  ## (C,) float32: scale of the couplings J of each chain, 1 for the model
    out_ptr,  ## (C, n_saved, L) int32: the kept sequences, written by the kernel
    final_ptr,  ## (C, L) int32: the last sequence of each chain, written by the kernel
    n_chains,  ## chains per model; chain c samples model c // n_chains
    L,  ## number of sites
    K,  ## number of states per site (21: 20 amino acids and a gap)
    T,  ## number of pair updates per chain, burn-in included
    P,  ## pair updates per scan, L (L - 1) / 2
    T_burn,  ## pair updates of the burn-in scans, which are not kept
    save_freq,  ## keep the sequence after every save_freq-th update of a scan
    n_per_scan,  ## sequences kept per scan, ceil(P / save_freq)
    BLOCK_L: tl.constexpr,  ## L rounded up to a power of 2
    BLOCK_K: tl.constexpr,  ## K rounded up to a power of 2
):
    """Block Gibbs sampling of M Potts models, n_chains chains each, C = M n_chains.

    Chain c samples exp(-(E_h(x) + lam[c] E_J(x))), where E_h and E_J are the field
    and coupling terms of the energy of model c // n_chains: lam[c] = 1 samples the
    model itself, and lam[c] < 1 a flattened version of it, for replica exchange.

    The launch grid is (C,): each program, the instance of this function with
    program_id c, runs chain c from start to end, so all C chains run in parallel
    and a chain uses one streaming multiprocessor. Within a program, the T pair
    updates run one after another in the loop below; the sequence stays in
    registers between them, so no update needs its own kernel launch.

    Triton works on blocks whose sizes are powers of 2, so the L sites and K states
    are padded to BLOCK_L and BLOCK_K: a tl.arange of BLOCK_L indexes all sites at
    once, and masks (m_l, m_k) mark the padding, which loads skip and stores leave
    untouched.

    J and h come transposed from their (K, K, L, L) and (K, L) layout so that the
    K values the inner loop reads together are adjacent in memory: for the local
    field of site i, the values J[a, x_k, i, k] over the state a of site i, at
    fixed (i, k, x_k), are Jt[i, k, x_k, 0:K], one contiguous read instead of K
    reads K L**2 floats apart.
    """
    ## ── this program's chain: offset every pointer to chain c and its model ───
    c = tl.program_id(0)
    ## the chains of a model share its parameters, which are not copied per chain
    m = c // n_chains
    ## int64 for the offsets that can exceed 2**31 when M or C is large
    Jt = Jt_ptr + m.to(tl.int64) * L * L * K * K
    hT = hT_ptr + m * L * K
    order = order_ptr + c.to(tl.int64) * T
    n_saved = ((T - T_burn) // P) * n_per_scan
    out = out_ptr + c.to(tl.int64) * n_saved * L
    seed = tl.load(seed_ptr + c)
    lam = tl.load(lam_ptr + c)

    ## ── index vectors and masks, the same for every update ─────────────────────
    ar_l = tl.arange(0, BLOCK_L)  ## site index k = 0, 1, ..., BLOCK_L - 1
    ar_k = tl.arange(0, BLOCK_K)  ## state index = 0, 1, ..., BLOCK_K - 1
    m_l = ar_l < L  ## real sites, not padding
    m_k = ar_k < K  ## real states, not padding
    ## a K x K grid of pair states (a, b): a, the state of site i, runs down the
    ## rows (a2 is a column vector), b, the state of site j, along the columns
    a2 = ar_k[:, None]
    b2 = ar_k[None, :]
    m2 = m_k[:, None] & m_k[None, :]
    ## flat index of pair state (a, b) in the K x K grid, a * BLOCK_K + b
    flat = a2 * BLOCK_K + b2

    ## the current sequence (x_0, ..., x_{L-1}), kept in registers across updates
    seq = tl.load(seq_ptr + c * L + ar_l, mask=m_l, other=0)

    for t in range(T):
        ## ── update t resamples sites i and j jointly ────────────────────────────
        p = tl.load(order + t)
        i = tl.load(table_ptr + 2 * p)
        j = tl.load(table_ptr + 2 * p + 1)
        ## the other sites k != i, j, whose states stay fixed in this update
        m_rest = m_l & (ar_l != i) & (ar_l != j)
        ## a K x L block mask: real states a, other sites k
        m_g = m_k[:, None] & m_rest[None, :]

        ## ── local fields f_i(a) = h_i(a) + lam sum_{k != i, j} J_ik(a, x_k) ──────
        ## off_i[k] is the offset of Jt[i, k, x_k, 0]; adding a2 gives a K x L block
        ## whose element (a, k) is Jt[i, k, x_k, a] = J_ik(a, x_k); summing over k
        ## (axis 1) leaves one value per state a of site i
        off_i = ((i * L + ar_l) * K + seq) * K
        f_i = lam * tl.sum(
            tl.load(Jt + off_i[None, :] + a2, mask=m_g, other=0.0), axis=1
        )
        f_i += tl.load(hT + i * K + ar_k, mask=m_k, other=0.0)  ## + h_i(a)
        ## the same for site j, one value per state b
        off_j = ((j * L + ar_l) * K + seq) * K
        f_j = lam * tl.sum(
            tl.load(Jt + off_j[None, :] + a2, mask=m_g, other=0.0), axis=1
        )
        f_j += tl.load(hT + j * K + ar_k, mask=m_k, other=0.0)

        ## ── log-probability of every pair state (a, b) of sites i and j ─────────
        ## the coupling between the two sites, J_ij(a, b) = Jt[i, j, b, a], as a
        ## K x K block; with it, log p(a, b | rest) =
        ## -(f_i(a) + f_j(b) + lam J_ij(a, b)) up to a constant, which sampling does
        ## not need
        J_ij = lam * tl.load(Jt + ((i * L + j) * K + b2) * K + a2, mask=m2, other=0.0)
        logits = -(f_i[:, None] + f_j[None, :] + J_ij)

        ## ── draw (a, b) from softmax(logits) by the Gumbel-max trick ────────────
        ## adding independent Gumbel noise -log(-log(u)), u ~ Uniform(0, 1), to
        ## every logit and taking the largest gives a sample of softmax(logits),
        ## with no normalization or cumulative sum. u is a Philox random number
        ## keyed by (seed + t, flat): a fresh stream for every update t and one
        ## number per pair state. Padding states get -inf, so they never win.
        u = tl.rand(seed + t, flat)
        score = tl.where(m2, logits - tl.log(-tl.log(u)), -float("inf"))
        ## the argmax is taken with 2-D reductions over the flat index of each
        ## element, not tl.argmax of a reshaped tensor: once the block is spread
        ## over the threads, tl.reshape here does not keep row-major order, and
        ## the flat index it gives comes back transposed. Take the largest score,
        ## then the smallest flat index that reaches it.
        best = tl.max(tl.max(score, axis=1), axis=0)
        idx = tl.min(
            tl.min(tl.where(score == best, flat, BLOCK_K * BLOCK_K), axis=1), axis=0
        )
        ## flat index back to the pair state: a = idx // BLOCK_K, b = idx % BLOCK_K
        seq = tl.where(ar_l == i, idx // BLOCK_K, seq)
        seq = tl.where(ar_l == j, idx % BLOCK_K, seq)

        ## ── keep the sequence after every save_freq-th update of a main scan ────
        ## t_main counts updates after the burn-in, t_scan the update within its
        ## scan, and s is the slot of this sequence in the output
        t_main = t - T_burn
        t_scan = t_main % P
        if (t_main >= 0) & (t_scan % save_freq == 0):
            s = (t_main // P) * n_per_scan + t_scan // save_freq
            tl.store(out + s * L + ar_l, seq, mask=m_l)

    tl.store(final_ptr + c * L + ar_l, seq, mask=m_l)
