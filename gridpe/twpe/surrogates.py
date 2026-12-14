"""Red-noise surrogates for irregularly sampled light curves.

Model: y_i = mu + X(t_i) + e_i, with X a stationary Ornstein-Uhlenbeck process (correlation
time tau, variance s2) and e_i ~ N(0, err_i^2) the reported photometric error. The exact
likelihood at arbitrary times comes from a scalar Kalman filter; it is maximized on a
(tau, s2) grid, with the filter vectorized over all grid points at once (one pass over the
time series). Surrogates are drawn from the fitted model at the same times and quantized to
the photometric resolution, so they also reproduce the ties of the real data.
"""
import numpy as np

from .processes import ou


def ou_loglik_grid(t, y, err, taus, s2s):
    """Log-likelihood of the OU + measurement-noise model on the grid taus x s2s."""
    t, y, err = (np.asarray(a, dtype=float) for a in (t, y, err))
    T, S = np.meshgrid(taus, s2s, indexing="ij")
    v = y - np.average(y, weights=1 / err ** 2)
    m = np.zeros_like(T)
    P = S.copy()
    ll = np.zeros_like(T)
    dt = np.diff(t, prepend=t[0])
    for i in range(len(t)):
        a = np.exp(-dt[i] / T)
        m = a * m
        P = a * a * P + S * (1 - a * a)
        St = P + err[i] ** 2
        r = v[i] - m
        ll -= 0.5 * (np.log(2 * np.pi * St) + r * r / St)
        K = P / St
        m = m + K * r
        P = (1 - K) * P
    return ll


def fit_ou(t, y, err, n_tau=48, n_s2=32):
    """Maximum-likelihood (tau, s2, mu) of the OU + measurement-noise model (grid search).

    tau spans 0.1 x the median sampling interval to the time baseline; s2 spans 1e-3 to 3
    times the sample variance. Returns a dict with tau, s2, mu and the log-likelihood.
    """
    t, y, err = (np.asarray(a, dtype=float) for a in (t, y, err))
    med = np.median(np.diff(t))
    taus = np.logspace(np.log10(0.1 * med), np.log10(t[-1] - t[0]), n_tau)
    var = max(y.var(), 1e-12)
    s2s = var * np.logspace(-3, np.log10(3), n_s2)
    ll = ou_loglik_grid(t, y, err, taus, s2s)
    i, j = np.unravel_index(np.argmax(ll), ll.shape)
    return dict(tau=taus[i], s2=s2s[j], mu=np.average(y, weights=1 / err ** 2), loglik=ll[i, j],
                tau_at_edge=i in (0, n_tau - 1), s2_at_edge=j in (0, n_s2 - 1))


def ou_surrogates(t, err, fit, n, rng=None, quantum=0.001):
    """n surrogate light curves (n, len(t)) from a fitted OU + noise model, quantized."""
    rng = np.random.default_rng(rng)
    t, err = np.asarray(t, dtype=float), np.asarray(err, dtype=float)
    out = np.empty((n, len(t)))
    for k in range(n):
        x = fit["mu"] + np.sqrt(fit["s2"]) * ou(t, fit["tau"], rng) + err * rng.standard_normal(len(t))
        out[k] = np.round(x / quantum) * quantum if quantum else x
    return out
