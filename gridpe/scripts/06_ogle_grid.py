"""Experiment 6: scale-fixed permutation entropy (grid PE) of the 150 OGLE-III stars.

For each star and target scale Delta (2-50 d), grid_pe with eps = 0.25 Delta and 8 grid offsets
gives H(Delta) and the number K of complete windows, at m = 3 and 4. The per-star null shuffles
the magnitudes among the observations and keeps the times, so the same nodes are filled, K is
identical and the finite-sample bias is the same; structure = <H_null> - H is therefore free of
that bias, and z = structure / sd(H_null). H_corr adds the Miller-Madow correction on an
effective sample size (twpe.grid_pe_corrected) for comparisons of absolute values. If the structure is pulsation, H(Delta) of different
stars should line up against Delta / P1 (catalogue period).

Outputs: results/ogle_grid.csv, results/ogle_grid_stats.txt, figs/fig8_ogle_grid.
Usage: python3 scripts/06_ogle_grid.py [--nnull 50] [--plot-only]
"""
import argparse
import sys
import zlib
from functools import partial
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import twpe  # noqa: E402
from twpe import ogle, style  # noqa: E402

MS, EPS, N_OFF = (3, 4), 0.25, 8
DELTAS = [2.0, 3.0, 5.0, 8.0, 13.0, 20.0, 30.0, 50.0]
TYPES = list(ogle.TYPES)
OUT = ROOT / "results" / "ogle_grid.csv"
STATS = ROOT / "results" / "ogle_grid_stats.txt"


def one_star(s, nnull):
    rng = np.random.default_rng(zlib.crc32(s["id"].encode()))
    t, x = s["t"], s["mag"]
    rows = []
    for m in MS:
        H_p = twpe.permutation_entropy(x, m)[0]
        for d in DELTAS:
            row = dict(star=s["id"], type=s["type"], P1=s["P1"], m=m, delta=d, H_p=H_p)
            try:
                H, H_corr, K, K_eff = twpe.grid_pe_corrected(x, t, m, delta=d, eps=EPS * d,
                                                             n_offsets=N_OFF, n_cal=20, rng=rng)
            except ValueError:
                rows.append(dict(row, H=np.nan, H_corr=np.nan, K=0))
                continue
            null = np.array([twpe.grid_pe(rng.permutation(x), t, m, delta=d, eps=EPS * d,
                                          n_offsets=N_OFF)[0] for _ in range(nnull)])
            sd = null.std()
            rows.append(dict(row, H=H, H_corr=H_corr, K=K, K_eff=K_eff, H_null=null.mean(),
                             H_null_sd=sd,
                             structure=null.mean() - H, z=(null.mean() - H) / sd if sd > 0 else np.nan))
    return rows


def compute(nnull):
    sample = ogle.load_sample()
    with Pool() as pool:
        rows = [r for c in pool.imap_unordered(partial(one_star, nnull=nnull), sample) for r in c]
    df = pd.DataFrame(rows).sort_values(["type", "star", "m", "delta"])
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    return df


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    return adj


def write_stats(df):
    lines = ["Grid PE of 150 OGLE-III stars (eps = 0.25 Delta, 8 offsets, per-star shuffle null)\n"]
    for m in MS:
        q = df[df.m == m]
        lines.append(f"m = {m}: median K | fraction of stars with z > 2 | median structure (x1e3)")
        tab = q.groupby(["delta", "type"]).agg(K=("K", "median"), sig=("z", lambda z: (z > 2).mean()),
                                               structure=("structure", lambda v: 1e3 * v.median()))
        lines.append(tab.unstack("type").round(2).to_string())
        lines.append("")
    lines.append("Finite-sample correction (Miller-Madow on K_eff): median K_eff/K and median H_corr - H")
    for m in MS:
        q = df[df.m == m]
        g = q.assign(r=q.K_eff / q.K, c=q.H_corr - q.H).groupby("delta")
        lines.append(f"  m = {m}: " + ", ".join(f"{d:g} d: {g.r.median()[d]:.2f} / {g.c.median()[d]:+.4f}"
                                              for d in DELTAS))
    lines.append("")
    q = df[df.m == 3]
    lines.append("Class differences in H (m = 3), Mann-Whitney two-sided, Holm-adjusted per scale:")
    pairs = list(combinations(range(3), 2))
    for d in DELTAS:
        g = [q[(q.delta == d) & (q.type == t)].H.dropna().to_numpy() for t in TYPES]
        res = [stats.mannwhitneyu(g[i], g[j], alternative="two-sided") for i, j in pairs]
        adj = holm([r.pvalue for r in res])
        lines.append(f"  Delta = {d:4g} d: " + "   ".join(
            f"{TYPES[i]}-{TYPES[j]} p={pa:.1e}" for (i, j), pa in zip(pairs, adj)))
    STATS.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(df):
    import matplotlib.pyplot as plt
    style.use()
    q = df[df.m == 3]
    fig, axes = plt.subplots(1, 3, figsize=(style.DOUBLE, 2.5), constrained_layout=True)

    ax = axes[0]
    for t in TYPES:
        c, mk = style.CLS[t]
        g = q[q.type == t].groupby("delta").K
        ax.plot(DELTAS, g.median(), color=c, marker=mk, ms=3.5, label=t)
        ax.fill_between(DELTAS, g.quantile(0.25), g.quantile(0.75), color=c, alpha=0.13, lw=0)
    ax.axhline(5 * 6, color=style.MUTED, lw=0.6, ls="--")
    ax.text(48, 5 * 6 * 1.1, r"$K = 5\,m!$", fontsize=6, color=style.MUTED, ha="right")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["2", "5", "10", "20", "50"]); ax.minorticks_off()
    ax.set_xlabel(r"scale $\Delta$ (d)")
    ax.set_ylabel(r"complete grid windows $K$ (median, IQR)")
    ax.legend(loc="lower left", fontsize=6)
    style.panel_label(ax, "a")

    ax = axes[1]
    for t in TYPES:
        c, mk = style.CLS[t]
        g = q[q.type == t].groupby("delta")
        ax.plot(DELTAS, g.H.median(), color=c, marker=mk, ms=3.5, label=f"{t}, grid PE")
        ax.fill_between(DELTAS, g.H.quantile(0.25), g.H.quantile(0.75), color=c, alpha=0.13, lw=0)
        ax.plot(DELTAS, g.H_null.median(), color=c, ls=":", lw=1)
    ax.plot([], [], color=style.MUTED, ls=":", lw=1, label="shuffle null (same K)")
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(["2", "5", "10", "20", "50"]); ax.minorticks_off()
    ax.set_xlabel(r"scale $\Delta$ (d)")
    ax.set_ylabel(r"$H(\Delta)$, $m=3$ (median, IQR)")
    ax.set_ylim(0.42, 1.02)
    ax.legend(loc="lower left", fontsize=6)
    style.panel_label(ax, "b")

    ax = axes[2]
    for t in TYPES:
        c, mk = style.CLS[t]
        r = q[(q.type == t) & q.H.notna()]
        ax.scatter(r.delta / r.P1, r.H_corr, s=5, marker=mk, color=c, alpha=0.5, lw=0, label=t)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\Delta / P_1$")
    ax.set_ylabel(r"$H(\Delta)$, $m=3$, finite-sample corrected")
    ax.legend(loc="lower right", fontsize=6, markerscale=1.8)
    style.panel_label(ax, "c")
    style.save(fig, "fig8_ogle_grid", ROOT / "figs")
    write_stats(df)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nnull", type=int, default=50)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    plot(pd.read_csv(OUT) if a.plot_only else compute(a.nnull))
