"""Ordinal-pattern estimators: permutation entropy, TWPE, statistical complexity, D_KL.

Everything here is vectorized over windows: a series of length N is handled with
O(m^2) array operations of length N, never a Python loop over samples, so the cost
is linear in N and series of 10^7 points are routine.

Conventions
-----------
* A window is (x_i, x_{i+tau}, ..., x_{i+(m-1)tau}); there are K = N - (m-1)tau windows.
* Each window is encoded as an integer in [0, m!) by the Lehmer code of its rank vector.
  Pattern distributions are therefore plain arrays of length m!, not dicts.
* Ties are broken by order of appearance (the earlier sample gets the lower rank), the
  same as ``np.argsort(..., kind='stable')``. The tie fraction is always reported, and
  windows with ties can be excluded (``ties='drop'``).
"""
from math import factorial

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

KL_EPS = 1e-12  # floor for patterns present in only one of the two distributions


# ─────────────────────────────────────────────────────────────────────────────
# Embedding and ordinal codes
# ─────────────────────────────────────────────────────────────────────────────

def n_windows(N, m, tau=1):
    K = N - (m - 1) * tau
    if K <= 0:
        raise ValueError(f"Series too short: N={N}, m={m}, tau={tau}")
    return K


def embed(x, m, tau=1):
    """(K, m) read-only view of the delay-embedded windows."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be one-dimensional")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains NaN or inf")
    n_windows(len(x), m, tau)
    return sliding_window_view(x, (m - 1) * tau + 1)[:, ::tau]


def ordinal_codes(x, m, tau=1):
    """Pattern code in [0, m!) and tie flag for every window.

    The Lehmer digit of position i is #{j > i : x_j < x_i}; with ties broken by order of
    appearance this is exactly the Lehmer code of argsort(argsort(window, stable)).
    """
    W = embed(x, m, tau)
    K = W.shape[0]
    codes = np.zeros(K, dtype=np.int64)
    ties = np.zeros(K, dtype=bool)
    for i in range(m - 1):
        digit = np.zeros(K, dtype=np.int64)
        for j in range(i + 1, m):
            digit += W[:, j] < W[:, i]
            ties |= W[:, j] == W[:, i]
        codes += digit * factorial(m - 1 - i)
    return codes, ties


def code_to_pattern(code, m):
    """Rank tuple of a Lehmer code (inverse of the encoding, for labelling)."""
    digits = []
    for i in range(m):
        f = factorial(m - 1 - i)
        digits.append(code // f)
        code %= f
    pool = list(range(m))
    return tuple(pool.pop(d) for d in digits)


# ─────────────────────────────────────────────────────────────────────────────
# Time weights
# ─────────────────────────────────────────────────────────────────────────────

def window_intervals(t, m, tau=1, interval="span"):
    """Time interval attached to each window.

    'span'  : t_{i+(m-1)tau} - t_i, the time the window covers (default).
    'first' : t_{i+1} - t_i, the interval to the next observation (original notebook).
    """
    t = np.asarray(t, dtype=float)
    if np.any(np.diff(t) <= 0):
        raise ValueError("Timestamps must be strictly increasing.")
    K = n_windows(len(t), m, tau)
    if interval == "span":
        return t[(m - 1) * tau:] - t[:K]
    if interval == "first":
        return t[1:K + 1] - t[:K]
    raise ValueError(f"unknown interval {interval!r}")


def window_max_gap(t, m, tau=1):
    """Largest consecutive sampling interval inside each window (length K)."""
    dt = np.diff(np.asarray(t, dtype=float))
    return sliding_window_view(dt, (m - 1) * tau).max(axis=1)


WEIGHTS = {
    "w1": lambda d: d,                # linear in the interval
    "w2": lambda d: 1.0 / d,          # inverse: dense sampling counts more
    "w3": lambda d: np.ones_like(d),  # uniform: recovers standard PE
}


def time_weights(t, m, tau=1, weight="w1", interval="span"):
    """Unnormalized per-window weights (normalization happens on the kept windows)."""
    fn = WEIGHTS[weight] if isinstance(weight, str) else weight
    return np.asarray(fn(window_intervals(t, m, tau, interval)), dtype=float)


# ─────────────────────────────────────────────────────────────────────────────
# Distributions and information quantities (all accept (..., m!) arrays)
# ─────────────────────────────────────────────────────────────────────────────

def pattern_probs(codes, m, weights=None):
    counts = np.bincount(codes, weights=weights, minlength=factorial(m))
    return counts / counts.sum()


def _xlogx(p):
    p = np.asarray(p, dtype=float)
    return np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)


def shannon(p, normalized=True):
    """Shannon entropy (nats) along the last axis; normalized by ln(n) if asked."""
    p = np.asarray(p, dtype=float)
    H = -_xlogx(p).sum(axis=-1)
    return H / np.log(p.shape[-1]) if normalized else H


def _js_max(n):
    """Jensen-Shannon divergence between a delta distribution and the uniform one."""
    return (-((n + 1) / (2 * n)) * np.log((n + 1) / (2 * n))
            + ((n - 1) / (2 * n)) * np.log(2 * n) - np.log(n) / 2)


def js_disequilibrium(p):
    """Jensen-Shannon divergence to the uniform distribution, normalized to [0, 1]."""
    p = np.asarray(p, dtype=float)
    n = p.shape[-1]
    js = shannon((p + 1.0 / n) / 2, False) - shannon(p, False) / 2 - np.log(n) / 2
    return js / _js_max(n)


def complexity(p):
    """Statistical complexity C = Q_JS * H (Lamberti / Rosso); returns (C, H, Q)."""
    H = shannon(p)
    Q = js_disequilibrium(p)
    return Q * H, H, Q


def kl_sym(p, q):
    """Symmetrized KL divergence 0.5*[KL(p||q) + KL(q||p)] along the last axis.

    Patterns present in only one distribution are floored at KL_EPS, as in the
    original notebook, so the two implementations agree.
    """
    p, q = np.broadcast_arrays(np.asarray(p, float), np.asarray(q, float))
    support = (p > 0) | (q > 0)
    pp = np.where(p > 0, p, KL_EPS)
    qq = np.where(q > 0, q, KL_EPS)
    return 0.5 * np.where(support, (pp - qq) * np.log(pp / qq), 0.0).sum(axis=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Public estimators
# ─────────────────────────────────────────────────────────────────────────────

def _window_mask(ties, ties_policy, t=None, m=None, tau=1, max_gap=None):
    keep = np.ones(len(ties), dtype=bool)
    if ties_policy == "drop":
        keep &= ~ties
    elif ties_policy != "stable":
        raise ValueError(f"unknown ties policy {ties_policy!r}")
    if max_gap is not None:
        keep &= window_max_gap(t, m, tau) <= max_gap
    if not keep.any():
        raise ValueError("No windows left after the tie/gap filters.")
    return keep


def permutation_entropy(x, m=4, tau=1, ties="stable"):
    """Bandt-Pompe permutation entropy. Returns (H_normalized, p) with p of length m!."""
    codes, tie = ordinal_codes(x, m, tau)
    keep = _window_mask(tie, ties)
    p = pattern_probs(codes[keep], m)
    return shannon(p), p


def twpe(x, t, m=4, tau=1, weight="w1", interval="span", ties="stable", max_gap=None):
    """Time-weighted permutation entropy. Returns (H_normalized, p_w)."""
    codes, tie = ordinal_codes(x, m, tau)
    w = time_weights(t, m, tau, weight, interval)
    keep = _window_mask(tie, ties, t, m, tau, max_gap)
    p_w = pattern_probs(codes[keep], m, w[keep])
    return shannon(p_w), p_w


def grid_pe(x, t, m=4, delta=1.0, eps=0.25, tau=1, n_offsets=1, ties="stable"):
    """Permutation entropy at time scale `delta` from irregular samples (nearest-node grid).

    Nodes s_k = t[0] + offset + k*delta; each node takes the observation nearest to it if it
    lies within eps (eps < delta/2, so an observation can fill at most one node), otherwise
    the node is empty. Only windows of m consecutive filled nodes are used, so every window
    has the regular geometry delta up to a timing error <= eps and no window crosses a gap.
    Values are the measured ones (no interpolation). Counts are pooled over n_offsets grid
    offsets evenly spaced in [0, delta). Returns (H_normalized, p, K) with K windows used.
    """
    x, t = np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    if not 0 < eps < delta / 2:
        raise ValueError("need 0 < eps < delta/2")
    if np.any(np.diff(t) <= 0):
        raise ValueError("t must be strictly increasing")
    L = (m - 1) * tau + 1
    counts = np.zeros(factorial(m))
    for off in np.arange(n_offsets) * delta / n_offsets:
        s = t[0] + off + delta * np.arange(int((t[-1] - t[0] - off) // delta) + 1)
        if len(s) < L:
            continue
        j = np.searchsorted(t, s).clip(1, len(t) - 1)
        j = np.where(s - t[j - 1] <= t[j] - s, j - 1, j)
        filled = np.abs(t[j] - s) <= eps
        codes, tie = ordinal_codes(np.where(filled, x[j], 0.0), m, tau)
        keep = sliding_window_view(filled, L)[:, ::tau].all(axis=1)
        if ties == "drop":
            keep &= ~tie
        elif ties != "stable":
            raise ValueError(f"unknown ties policy {ties!r}")
        counts += np.bincount(codes[keep], minlength=len(counts))
    K = int(counts.sum())
    if K == 0:
        raise ValueError("No complete windows on the grid; increase eps or delta.")
    p = counts / K
    return shannon(p), p, K


def grid_pe_corrected(x, t, m=4, delta=1.0, eps=0.25, tau=1, n_offsets=1, ties="stable",
                      n_cal=20, rng=None):
    """grid_pe with a Miller-Madow finite-sample correction on an effective sample size.

    Windows overlap and grid offsets reuse observations, so the K windows are not independent
    and the textbook (S-1)/2K correction is too small. K_eff is calibrated on the same nodes:
    the magnitudes are shuffled among the observation times n_cal times (identical filled nodes,
    true H = 1), and K_eff = (m! - 1) / (2 b), with b the mean plug-in deficit in nats.
    Then H_corr = H + (S_obs - 1) / (2 K_eff ln m!), S_obs the number of observed patterns.
    Returns (H, H_corr, K, K_eff).
    """
    rng = np.random.default_rng(rng)
    kw = dict(m=m, delta=delta, eps=eps, tau=tau, n_offsets=n_offsets, ties=ties)
    H, p, K = grid_pe(x, t, **kw)
    lnM = np.log(factorial(m))
    b = lnM * (1 - np.mean([grid_pe(rng.permutation(x), t, **kw)[0] for _ in range(n_cal)]))
    K_eff = (factorial(m) - 1) / (2 * b) if b > 0 else np.inf
    return H, H + (np.count_nonzero(p) - 1) / (2 * K_eff * lnM), K, K_eff


def weight_permutation_null(codes, w, m, p=None, n_perm=500, rng=None, batch_elems=4_000_000):
    """Null distribution of D_KL[p, p_w] when the weights carry no information.

    The weights are permuted among the windows (pattern sequence kept fixed), which
    preserves the pattern counts and the weight distribution and destroys only the
    association between a window's pattern and its time interval. Returns the array of
    n_perm null D_KL values. Batched so memory stays bounded for very long series.
    """
    rng = np.random.default_rng(rng)
    n = factorial(m)
    K = len(codes)
    if p is None:
        p = pattern_probs(codes, m)
    out = np.empty(n_perm)
    batch = max(1, batch_elems // K)
    for s in range(0, n_perm, batch):
        b = min(batch, n_perm - s)
        wp = rng.permuted(np.broadcast_to(w, (b, K)), axis=1)
        flat = (np.arange(b)[:, None] * n + codes[None, :]).ravel()
        q = np.bincount(flat, weights=wp.ravel(), minlength=b * n).reshape(b, n)
        q /= q.sum(axis=1, keepdims=True)
        out[s:s + b] = kl_sym(p, q)
    return out


def analyze(x, t, m=4, tau=1, weight="w1", interval="span", ties="stable",
            max_gap=None, n_perm=0, rng=None):
    """Everything for one series on a common set of windows.

    Returns a dict with H_p, H_tw, C_p, C_tw, Q_p, Q_tw, D_KL, (D_KL null mean/sd, z and
    permutation p-value if n_perm > 0), tie_frac, gap_frac (fraction of windows removed by
    max_gap), K (windows used), S (occupied patterns), and the distributions p, p_w.
    """
    codes, tie = ordinal_codes(x, m, tau)
    w_all = time_weights(t, m, tau, weight, interval)
    keep = _window_mask(tie, ties, t, m, tau, max_gap)
    c, w = codes[keep], w_all[keep]
    p = pattern_probs(c, m)
    p_w = pattern_probs(c, m, w)
    C_p, H_p, Q_p = complexity(p)
    C_tw, H_tw, Q_tw = complexity(p_w)
    out = dict(H_p=float(H_p), H_tw=float(H_tw), C_p=float(C_p), C_tw=float(C_tw),
               Q_p=float(Q_p), Q_tw=float(Q_tw), D_KL=float(kl_sym(p, p_w)),
               tie_frac=float(tie.mean()),
               gap_frac=0.0 if max_gap is None else
               float((window_max_gap(t, m, tau) > max_gap).mean()),
               K=int(keep.sum()), S=int((p > 0).sum()), p=p, p_w=p_w)
    if n_perm:
        null = weight_permutation_null(c, w, m, p, n_perm, rng)
        sd = null.std(ddof=1)
        z = (out["D_KL"] - null.mean()) / sd if sd > 0 else np.nan  # sd = 0: constant weights
        out.update(D_KL_null_mean=float(null.mean()), D_KL_null_sd=float(sd), D_KL_z=float(z),
                   D_KL_pval=float((1 + np.sum(null >= out["D_KL"])) / (1 + n_perm)))
    return out


def dkl_noise_floor(S, K, cv_w):
    """Expected D_KL when weights are i.i.d. noise independent of the pattern:
    E[D_KL] ~ CV_w^2 (S - 1) / (2K), S = occupied patterns, CV_w = weight coefficient
    of variation (first-order delta method; checked in tests/run_tests.py)."""
    return cv_w ** 2 * (S - 1) / (2 * K)


# ─────────────────────────────────────────────────────────────────────────────
# Boundaries of the complexity-entropy plane
# ─────────────────────────────────────────────────────────────────────────────

def ch_bounds(m=4, n_H=500, n_p=600):
    """Lower and upper boundaries C_min(H), C_max(H) of the C-H plane.

    Extremes over the family {one component p, r components (1-p)/r, rest zero},
    r = 1..n-1, both branches of p (Martin, Plastino & Rosso 2006). Closed form, so
    each r costs one vectorized evaluation. Returns (H_grid, C_min, C_max).
    """
    n = factorial(m)
    lnn = np.log(n)
    js_max = _js_max(n)
    Hg = np.linspace(0.0, 1.0, n_H)
    Cmax = np.full(n_H, -np.inf)
    Cmin = np.full(n_H, np.inf)
    for r in range(1, n):
        n0 = n - 1 - r
        for lo, hi in ((0.0, 1.0 / (r + 1)), (1.0 / (r + 1), 1.0)):
            pp = np.linspace(lo, hi, n_p)
            q = (1 - pp) / r
            S = -(_xlogx(pp) + r * _xlogx(q))
            Smix = -(_xlogx((pp + 1 / n) / 2) + r * _xlogx((q + 1 / n) / 2)
                     + n0 * _xlogx(np.full_like(pp, 1 / (2 * n))))
            H = S / lnn
            C = (Smix - S / 2 - lnn / 2) / js_max * H
            o = np.argsort(H)
            H, C = H[o], C[o]
            ok = (Hg >= H[0] - 1e-12) & (Hg <= H[-1] + 1e-12)
            ci = np.interp(Hg[ok], H, C)
            Cmax[ok] = np.maximum(Cmax[ok], ci)
            Cmin[ok] = np.minimum(Cmin[ok], ci)
    good = np.isfinite(Cmax)
    return Hg[good], Cmin[good], Cmax[good]
