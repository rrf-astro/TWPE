"""Self-checks for the v2 package. Run from TWPE-v2/:  python3 tests/run_tests.py

1. Regression: with interval='first' v2 reproduces the original notebook (Cell 1 functions,
   read with ast) to rounding error, on synthetic series and on all 150 OGLE stars.
2. Exact properties: uniform-sampling limit, code bijection, ties, extremes of H/Q/C.
3. The weight-noise floor of D_KL, the permutation null, the recurrence solver.
"""
import ast
import json
import sys
import time
import warnings
from itertools import permutations
from math import factorial
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import twpe  # noqa: E402
from twpe import ogle, processes, surrogates  # noqa: E402

NB = ROOT.parent / "twpe_analysis.ipynb"
FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    if not ok:
        FAILED.append(name)


def load_v1():
    """Function definitions of notebook Cell 1 (no side effects: figures dir, prints)."""
    src = "".join(json.load(open(NB))["cells"][1]["source"])
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "WEIGHT_FUNCTIONS"
                                                  for t in n.targets))]
    ns = {}
    exec(compile(ast.Module(keep, []), "cell1", "exec"), ns)
    warnings.filterwarnings("ignore", message="N=")  # v1's short-series warning
    return ns


def dict_to_vec(d, m):
    """v1 pattern dict -> v2 vector (index = Lehmer code of the rank tuple)."""
    v = np.zeros(factorial(m))
    for pat, val in d.items():
        code = sum(sum(pat[j] < pat[i] for j in range(i + 1, m)) * factorial(m - 1 - i)
                   for i in range(m))
        v[code] = val
    return v


# ─────────────────────────────────────────────────────────────────────────────
def test_regression_v1():
    v1 = load_v1()
    rng = np.random.default_rng(3)
    cases = [("white noise", rng.standard_normal(800), processes.gamma_times(800, 0.7, rng)),
             ("ties (rounded)", np.round(rng.standard_normal(800), 1), processes.gamma_times(800, 1.5, rng)),
             ("monotone", np.arange(300.0), np.arange(300.0))]
    worst = 0.0
    for name, x, t in cases:
        for m in (3, 4, 5):
            H1, p1 = v1["permutation_entropy"](x, m=m)
            H2, p2 = twpe.permutation_entropy(x, m=m)
            Ht1, pw1, _ = v1["twpe"](x, t, m=m, w_func="w1")
            Ht2, pw2 = twpe.twpe(x, t, m=m, weight="w1", interval="first")
            C1 = v1["complexity_twpe"](x, t, m=m, w_func="w1")[0]
            C2 = twpe.complexity(pw2)[0]
            k1 = v1["kl_sym"](p1, pw1)
            k2 = twpe.kl_sym(p2, pw2)
            d = max(abs(H1 - H2), abs(Ht1 - Ht2), abs(C1 - C2), abs(k1 - k2),
                    np.abs(dict_to_vec(p1, m) - p2).max(), np.abs(dict_to_vec(pw1, m) - pw2).max())
            worst = max(worst, d)
    check("v1 == v2 on synthetic series (m=3,4,5, with ties)", worst < 1e-12, f"max|diff|={worst:.1e}")

    worst = 0.0
    stars = ogle.load_sample()
    for s in stars:
        Hp1, p1 = v1["permutation_entropy"](s["mag"], m=4)
        Ht1, pw1, _ = v1["twpe"](s["mag"], s["t"], m=4, w_func="w1")
        C1 = v1["complexity_twpe"](s["mag"], s["t"], m=4, w_func="w1")[0]
        r = twpe.analyze(s["mag"], s["t"], m=4, interval="first")
        worst = max(worst, abs(Hp1 - r["H_p"]), abs(Ht1 - r["H_tw"]), abs(C1 - r["C_tw"]),
                    abs(v1["kl_sym"](p1, pw1) - r["D_KL"]))
    check(f"v1 == v2 on the {len(stars)} OGLE stars (H_p, H_TWPE, C_TWPE, D_KL)",
          worst < 1e-12, f"max|diff|={worst:.1e}")

    Hb1, lo1, hi1 = v1["compute_cbounds"](m=4)
    Hb2, lo2, hi2 = twpe.ch_bounds(m=4)
    d = max(np.abs(np.interp(Hb1, Hb2, hi2) - hi1).max(), np.abs(np.interp(Hb1, Hb2, lo2) - lo1).max())
    check("C-H boundaries agree with v1 compute_cbounds", d < 2e-3, f"max|diff|={d:.1e}")
    return v1


def test_exact_properties():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5000)
    t = np.arange(5000.0) * 3.7
    for m in (3, 4, 5, 6):
        H, _ = twpe.permutation_entropy(x, m)
        for interval in ("span", "first"):
            for w in ("w1", "w2", "w3"):
                Ht, _ = twpe.twpe(x, t, m, weight=w, interval=interval)
                assert abs(H - Ht) < 1e-12
    check("uniform sampling: H_TWPE == H_p for every weight/interval, m=3..6", True)

    for m in (3, 4, 5):
        codes = []
        for pat in permutations(range(m)):  # a window whose rank vector is `pat`
            c, _ = twpe.ordinal_codes(np.array(pat, float), m)
            codes.append(int(c[0]))
            assert twpe.code_to_pattern(int(c[0]), m) == pat
        assert sorted(codes) == list(range(factorial(m)))
    check("Lehmer coding is a bijection onto [0, m!) and inverts", True)

    _, tie = twpe.ordinal_codes(np.array([1.0, 2.0, 2.0, 0.5, 2.0]), 3)
    check("tie detection", list(tie) == [True, True, True], str(tie))
    _, tie = twpe.ordinal_codes(np.array([1.0, 2.0, 3.0, 0.5, 2.5]), 3)
    check("no false ties", not tie.any())
    c, _ = twpe.ordinal_codes(np.array([2.0, 2.0, 2.0]), 3)
    check("all-equal window is the identity pattern (stable rule)", c[0] == 0)

    H, p = twpe.permutation_entropy(np.arange(100.0), 4)
    C, Hn, Q = twpe.complexity(p)
    check("monotone series: H=0, Q=1, C=0", abs(H) < 1e-15 and abs(Q - 1) < 1e-12 and C == 0)
    n = 24
    C, Hn, Q = twpe.complexity(np.full(n, 1 / n))
    check("uniform distribution: H=1, Q=0", abs(Hn - 1) < 1e-12 and abs(Q) < 1e-12)

    Hb, lo, hi = twpe.ch_bounds(4)
    P = rng.dirichlet(np.full(24, 0.3), 3000)
    P[:1000, :12] = 0
    P /= P.sum(1, keepdims=True)
    C, H, _ = twpe.complexity(P)
    ok = np.all(C <= np.interp(H, Hb, hi) + 1e-6) & np.all(C >= np.interp(H, Hb, lo) - 1e-6)
    check("random distributions lie inside the C-H boundaries", bool(ok))


def test_noise_floor_and_null():
    rng = np.random.default_rng(1)
    N, m = 4000, 4
    x = rng.standard_normal(N)
    codes, _ = twpe.ordinal_codes(x, m)
    p = twpe.pattern_probs(codes, m)
    K = len(codes)
    for cv in (0.5, 1.0, 3.0):
        k = 1 / cv ** 2
        d = [twpe.kl_sym(p, twpe.pattern_probs(codes, m, rng.gamma(k, 1 / k, K))) for _ in range(300)]
        pred = twpe.dkl_noise_floor(int((p > 0).sum()), K, cv)
        rel = np.mean(d) / pred - 1
        check(f"D_KL weight-noise floor CV^2(S-1)/2K at CV={cv}", abs(rel) < 0.1, f"rel. err {rel:+.3f}")

    t = processes.gamma_times(N, 1.0, rng)
    r = twpe.analyze(x, t, m, n_perm=400, rng=2)
    check("permutation null: |z| small when weights are independent of x",
          abs(r["D_KL_z"]) < 3, f"z={r['D_KL_z']:+.2f}")


def test_recurrence():
    rng = np.random.default_rng(4)
    a = np.exp(-rng.exponential(0.3, 20000))
    b = rng.standard_normal(20000)
    x = np.empty(20001)
    x[0] = 0.7
    for i in range(20000):
        x[i + 1] = a[i] * x[i] + b[i]
    d = np.abs(processes.linear_recurrence(a, b, 0.7) - x).max()
    check("block-wise linear recurrence == loop", d < 1e-9, f"max|diff|={d:.1e}")
    t = processes.gamma_times(200000, 0.0)
    y = processes.ou(t, 5.0, 0)
    r1 = np.corrcoef(y[:-1], y[1:])[0, 1]
    check("OU: lag-1 autocorrelation = exp(-dt/tau_c)", abs(r1 - np.exp(-0.2)) < 0.01,
          f"{r1:.4f} vs {np.exp(-0.2):.4f}")
    t = processes.gamma_times(100000, 2.0, 5)
    check("gamma_times: requested CV", abs(processes.cv(t) - 2.0) < 0.05, f"CV={processes.cv(t):.3f}")


def test_grid_pe():
    rng = np.random.default_rng(6)
    x = rng.standard_normal(3000)
    t = np.arange(3000.0) * 2.5
    for m in (3, 4, 5):
        H, p = twpe.permutation_entropy(x, m)
        Hg, pg, K = twpe.grid_pe(x, t, m, delta=2.5, eps=0.3)
        assert K == len(x) - m + 1 and np.abs(p - pg).max() < 1e-15
    check("grid PE on a regular grid == PE (m=3..5)", True)

    tj = t + rng.uniform(-0.5, 0.5, len(t))  # jitter < eps: same nodes, same values
    tj[[0, -1]] = t[[0, -1]]  # the grid is anchored at t[0]
    _, pg, _ = twpe.grid_pe(x, tj, 4, delta=2.5, eps=0.6)
    tg = np.delete(t, np.arange(100, 3000, 300))  # one missing sample every 300
    _, _, K = twpe.grid_pe(x[np.isin(t, tg)], tg, 4, delta=2.5, eps=0.3)
    check("grid PE: jitter within eps is ignored; windows never cross an empty node",
          np.abs(pg - twpe.permutation_entropy(x, 4)[1]).max() < 1e-15 and K == 2997 - 10 * 4,
          f"K={K}")

    for d in (0.3, 1.0, 3.0):
        r = np.exp(-d)
        # regularly sampled OU is an exact AR(1); lfilter is much faster than processes.ou here
        y = lfilter([np.sqrt(1 - r * r)], [1, -r], rng.standard_normal(1_000_000))[1000:]
        _, pe = twpe.permutation_entropy(y, 3)
        err = np.abs(pe - processes.gaussian_pattern_probs_m3(r, r * r)).max()
        assert err < 3e-3, (d, err)
    check("exact Gaussian m=3 pattern probabilities match a 1e6-point OU (3 scales)", True)


def test_grid_pe_corrected():
    rng = np.random.default_rng(10)
    t = processes.gamma_times(1500, 2.0, rng)
    raw, cor = [], []
    for _ in range(30):
        H, Hc, K, K_eff = twpe.grid_pe_corrected(rng.standard_normal(len(t)), t, 3, delta=2.0, eps=0.5,
                                                 n_offsets=8, n_cal=20, rng=rng)
        raw.append(H); cor.append(Hc)
    check("finite-sample correction: white noise on an irregular grid is unbiased after correction",
          abs(np.mean(cor) - 1) < 3e-3 < 1 - np.mean(raw) and K_eff < K,
          f"raw {np.mean(raw):.4f}, corrected {np.mean(cor):.4f}, K_eff/K {K_eff / K:.2f}")


def test_surrogates():
    rng = np.random.default_rng(9)
    t = processes.gamma_times(800, 2.0, rng, mean_dt=3.0)
    err = np.full(len(t), 0.006)
    ok = []
    for tau, sd in ((5.0, 0.02), (60.0, 0.1)):
        y = np.round(17 + sd * processes.ou(t, tau, rng) + err * rng.standard_normal(len(t)), 3)
        f = surrogates.fit_ou(t, y, err)
        ok.append(0.5 < f["tau"] / tau < 2 and 0.6 < np.sqrt(f["s2"]) / sd < 1.6)
    check("OU + noise maximum likelihood recovers tau and sigma within a factor 2", all(ok))
    s = surrogates.ou_surrogates(t, err, f, 3, rng)
    check("surrogates are quantized to 0.001 mag", np.allclose(s * 1000, np.round(s * 1000)))


def test_speed(v1):
    x = np.random.default_rng(0).standard_normal(20000)
    t = processes.gamma_times(20000, 1.0, 0)
    t0 = time.perf_counter(); v1["twpe"](x, t, m=4); a = time.perf_counter() - t0
    t0 = time.perf_counter(); twpe.twpe(x, t, m=4); b = time.perf_counter() - t0
    check("vectorized TWPE is faster than v1 (N=2e4, m=4)", b < a, f"v1 {a:.3f}s, v2 {b:.4f}s, x{a / b:.0f}")


if __name__ == "__main__":
    v1 = test_regression_v1()
    test_exact_properties()
    test_noise_floor_and_null()
    test_recurrence()
    test_grid_pe()
    test_grid_pe_corrected()
    test_surrogates()
    test_speed(v1)
    print(f"\n{'ALL PASSED' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    sys.exit(1 if FAILED else 0)
