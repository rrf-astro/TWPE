"""Test processes that live in continuous time, so they can be observed at any timestamps.

This is the key difference from the original notebook, where values were generated on an
index grid and random timestamps were attached afterwards (so the cadence never touched
the values). Here every process is evaluated *at* the sampling times.

Sampling schemes
----------------
gamma_times : i.i.d. Gamma intervals with exact coefficient of variation CV (CV = 0 is the
              uniform grid). Covers the CV ~ 3 regime of real survey cadences.
rescale     : maps any timestamp set (e.g. a real OGLE cadence) to a target mean interval.
"""
import numpy as np
from scipy.integrate import solve_ivp


# ─────────────────────────────────────────────────────────────────────────────
# Sampling
# ─────────────────────────────────────────────────────────────────────────────

def gamma_times(N, cv, rng=None, mean_dt=1.0):
    """N strictly increasing timestamps starting at 0 with Gamma-distributed intervals."""
    if cv == 0:
        return np.arange(N, dtype=float) * mean_dt
    rng = np.random.default_rng(rng)
    k = 1.0 / cv ** 2
    dt = rng.gamma(k, mean_dt / k, N - 1)
    dt = np.maximum(dt, 1e-9 * mean_dt)  # Gamma with k < 1 can underflow to 0
    return np.concatenate([[0.0], np.cumsum(dt)])


def rescale(t, mean_dt=1.0):
    t = np.asarray(t, dtype=float)
    return (t - t[0]) * (mean_dt / np.mean(np.diff(t)))


def cv(t):
    dt = np.diff(t)
    return dt.std() / dt.mean()


# ─────────────────────────────────────────────────────────────────────────────
# Linear recurrence x_i = a_i x_{i-1} + b_i without a Python loop over samples
# ─────────────────────────────────────────────────────────────────────────────

def linear_recurrence(a, b, x0, max_log=8.0):
    """Solve x_i = a_i x_{i-1} + b_i, 0 < a_i <= 1, with block-wise cumulative products.

    Within a block x_i = P_i (x_s + sum_k b_k / P_k), P_i = prod a. Blocks are cut where
    -log P exceeds max_log so 1/P stays below e^max_log and rounding error stays ~1e-12.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = len(a)
    x = np.empty(n + 1)
    x[0] = x0
    la = np.log(a)
    s = 0
    while s < n:
        cl = np.cumsum(la[s:])
        e = s + max(1, int(np.searchsorted(-cl, max_log, side="right")))
        P = np.exp(cl[:e - s])
        x[s + 1:e + 1] = P * (x[s] + np.cumsum(b[s:e] / P))
        s = e
    return x


# ─────────────────────────────────────────────────────────────────────────────
# Processes
# ─────────────────────────────────────────────────────────────────────────────

def ou(t, tau_c, rng=None):
    """Stationary unit-variance Ornstein-Uhlenbeck process with correlation time tau_c,
    sampled exactly at times t (the continuous-time AR(1): uniform sampling with step dt
    gives an AR(1) with rho = exp(-dt / tau_c))."""
    rng = np.random.default_rng(rng)
    a = np.exp(-np.diff(t) / tau_c)
    b = np.sqrt(1.0 - a ** 2) * rng.standard_normal(len(a))
    return linear_recurrence(a, b, rng.standard_normal())


def harmonic_ou(t, period, amp=1.0, tau_c=None, noise=1.0, rng=None):
    """Sinusoid of a given period plus OU red noise: a minimal pulsating-star model.

    tau_c defaults to period / 10; amp/noise sets the signal-to-noise ratio."""
    rng = np.random.default_rng(rng)
    tau_c = period / 10 if tau_c is None else tau_c
    phase = rng.uniform(0, 2 * np.pi)
    return amp * np.sin(2 * np.pi * np.asarray(t) / period + phase) + noise * ou(t, tau_c, rng)


def _lorenz_rhs(_, s, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    x, y, z = s
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]


def lorenz_x(t, rng=None, transient=50.0, rtol=1e-9, atol=1e-9):
    """x-component of the Lorenz-63 system at times t (adaptive DOP853, dense output).

    A random initial condition is integrated for `transient` time units before t[0] so
    the samples lie on the attractor."""
    rng = np.random.default_rng(rng)
    t = np.asarray(t, dtype=float)
    s0 = rng.standard_normal(3) + np.array([0.0, 0.0, 25.0])
    warm = solve_ivp(_lorenz_rhs, (0.0, transient), s0, method="DOP853", rtol=rtol, atol=atol)
    sol = solve_ivp(_lorenz_rhs, (t[0], t[-1]), warm.y[:, -1], method="DOP853",
                    t_eval=t, rtol=rtol, atol=atol)
    return sol.y[0]


def gaussian_pattern_probs_m3(rho1, rho2):
    """Exact m=3 ordinal-pattern probabilities of a stationary Gaussian process whose
    autocorrelation at lags Delta and 2*Delta is rho1, rho2 (Bandt & Shiha 2007).

    The monotone patterns 012 and 210 have probability (1/pi) arcsin(sqrt((1-rho2)/(1-rho1))/2)
    and the other four share the rest equally. Returned in Lehmer-code order (length 6).
    For OU, rho1 = exp(-Delta/tau_c) and rho2 = rho1**2.
    """
    a = np.arcsin(0.5 * np.sqrt((1.0 - rho2) / (1.0 - rho1))) / np.pi
    return np.array([a, (1 - 2 * a) / 4, (1 - 2 * a) / 4, (1 - 2 * a) / 4, (1 - 2 * a) / 4, a])


# Reference processes used by the synthetic experiments. The mean sampling interval is
# 1 in every case; each entry gives the generator and a short label.
PROCESSES = {
    "OU fast": (lambda t, rng: ou(t, 1.0, rng), r"OU, $\tau_c=\langle\Delta t\rangle$"),
    "OU slow": (lambda t, rng: ou(t, 10.0, rng), r"OU, $\tau_c=10\langle\Delta t\rangle$"),
    "Harmonic": (lambda t, rng: harmonic_ou(t, 25.0, amp=1.0, noise=0.3, rng=rng),
                 r"sinusoid $P=25\langle\Delta t\rangle$ + OU"),
    "Lorenz": (lambda t, rng: lorenz_x(0.05 * t, rng), r"Lorenz $x$, $\langle\Delta t\rangle=0.05$"),
}
