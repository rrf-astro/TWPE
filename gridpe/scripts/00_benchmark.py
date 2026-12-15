"""Runtime of v1 (notebook Cell 1, Python loop over windows) vs v2 (vectorized) for TWPE.

v1 is timed up to N = 1e5 (it is linear, about 2 s per 1e6 points); v2 up to N = 1e7.
Outputs: results/benchmark.csv, figs/figS3_benchmark.
Usage: python3 scripts/00_benchmark.py [--plot-only]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import twpe  # noqa: E402
from twpe import processes as P, style  # noqa: E402

OUT = ROOT / "results" / "benchmark.csv"


def best_of(fn, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return min(ts)


def compute():
    from run_tests import load_v1
    v1 = load_v1()
    rng = np.random.default_rng(0)
    rows = []
    for m in (4, 6):
        for N in np.logspace(3, 7, 9).astype(int):
            x = rng.standard_normal(N)
            t = P.gamma_times(N, 1.0, rng)
            reps = 5 if N <= 1e5 else 2
            rows.append(dict(version="v2", m=m, N=N, seconds=best_of(lambda: twpe.twpe(x, t, m), reps)))
            if N <= 1e5:
                rows.append(dict(version="v1", m=m, N=N,
                                 seconds=best_of(lambda: v1["twpe"](x, t, m=m), 2)))
            print(rows[-1])
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    return df


def plot(df):
    import matplotlib.pyplot as plt
    style.use()
    fig, ax = plt.subplots(figsize=(style.SINGLE, 2.4), constrained_layout=True)
    for (ver, m), q in df.groupby(["version", "m"]):
        c = style.EST["first"][0] if ver == "v1" else style.EST["span"][0]
        ax.plot(q.N, q.seconds, color=c, marker="o" if m == 4 else "s", ls="-" if m == 4 else "--",
                ms=3.5, label=f"{ver} ({'notebook loop' if ver == 'v1' else 'vectorized'}), m={m}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("series length $N$")
    ax.set_ylabel("time per TWPE evaluation (s)")
    r = df.pivot_table(index=["m", "N"], columns="version", values="seconds").dropna()
    sp = (r.v1 / r.v2)
    ax.set_title(f"speed-up at N=1e5: {sp.xs(4).iloc[-1]:.0f}x (m=4), {sp.xs(6).iloc[-1]:.0f}x (m=6)",
                 loc="left", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=7.5)
    style.save(fig, "figS3_benchmark", ROOT / "figs")
    print(r.assign(speedup=sp).to_string(float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    plot(pd.read_csv(OUT) if a.plot_only else compute())
