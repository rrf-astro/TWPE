"""Experiment 4: sensitivity to the embedding dimension m and to the weight function.

All 150 OGLE stars (v1 used the first 20 Miras and OSARGs), m = 3..6, H_p and TWPE with w1 and
w2 (window span). With K ~ 500 windows per star, m = 5 (120 patterns) and m = 6 (720 patterns)
are in the regime K < 5 m! where the plug-in entropy is strongly biased downward; v1 silenced the
corresponding warning. Here the regime is marked on the figure and K/m! is in the CSV.

Outputs: results/sensitivity.csv, figs/fig5_sensitivity.
Usage: python3 scripts/04_sensitivity.py [--plot-only]
"""
import argparse
import sys
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import twpe  # noqa: E402
from twpe import ogle, style  # noqa: E402

MS = [3, 4, 5, 6]
OUT = ROOT / "results" / "sensitivity.csv"
TYPES = list(ogle.TYPES)


def compute():
    rows = []
    for s in ogle.load_sample():
        for m in MS:
            H_p, _ = twpe.permutation_entropy(s["mag"], m)
            H_w1, _ = twpe.twpe(s["mag"], s["t"], m, weight="w1")
            H_w2, _ = twpe.twpe(s["mag"], s["t"], m, weight="w2")
            K = len(s["t"]) - m + 1
            rows.append(dict(star=s["id"], type=s["type"], m=m, K=K, K_over_mfact=K / factorial(m),
                             H_p=H_p, H_w1=H_w1, H_w2=H_w2))
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    return df


def plot(df):
    import matplotlib.pyplot as plt
    style.use()
    fig, axes = plt.subplots(1, 4, figsize=(style.DOUBLE, 2.3), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1.05]))
    series = (("H_p", "Hp", r"$H_p$"), ("H_w1", "span", r"TWPE $w_1$"), ("H_w2", "w2", r"TWPE $w_2$"))
    kmin = df.groupby("m").K_over_mfact.median()
    for ax, t, lab in zip(axes[:3], TYPES, "abc"):
        q = df[df.type == t].groupby("m")
        ax.axvspan(4.5, 6.3, color="#f2f2f2", lw=0, zorder=0)
        for col, key, label in series:
            c, mk, ls, _ = style.EST[key]
            med = q[col].median()
            lo, hi = q[col].quantile(0.25), q[col].quantile(0.75)
            ax.fill_between(MS, lo, hi, color=c, alpha=0.13, lw=0)
            ax.plot(MS, med, color=c, marker=mk, ls=ls, ms=3.5, label=label)
        ax.set_xticks(MS)
        ax.set_xlim(2.7, 6.3)
        ax.set_ylim(0.3, 1.0)
        ax.set_xlabel("embedding dimension $m$")
        ax.set_title(t, loc="left", fontsize=7)
        style.panel_label(ax, lab)
        if t == "Mira":
            ax.set_ylabel("normalized entropy (median, IQR)")
        if t == "OSARG":
            ax.text(5.4, 0.33, f"$K<5\\,m!$\n$K/m!\\approx${kmin[5]:.1f}, {kmin[6]:.1f}",
                    ha="center", fontsize=6, color=style.MUTED)
    axes[0].legend(loc="lower left", fontsize=6)

    ax = axes[3]
    q = df[df.m == 4]
    lim = [min(0.2, q[["H_w1", "H_w2"]].min().min() - 0.02), 1.0]  # room for the legend
    ax.plot(lim, lim, color=style.MUTED, lw=0.6, ls="--")
    for t in TYPES:
        c, mk = style.CLS[t]
        r = q[q.type == t]
        rho = np.corrcoef(r.H_w1, r.H_w2)[0, 1]
        ax.scatter(r.H_w1, r.H_w2, marker=mk, s=9, color=c, label=f"{t} {rho:.2f}")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"TWPE $w_1$ ($m=4$)")
    ax.set_ylabel(r"TWPE $w_2$ ($m=4$)")
    ax.legend(loc="upper left", fontsize=6, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.3)
    ax.set_title("weight function (Pearson r)", loc="left", fontsize=7)
    style.panel_label(ax, "d")
    style.save(fig, "fig5_sensitivity", ROOT / "figs")
    print(df.groupby(["type", "m"])[["H_p", "H_w1", "H_w2", "K_over_mfact"]].median()
          .to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    plot(pd.read_csv(OUT) if a.plot_only else compute())
