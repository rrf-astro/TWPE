"""Experiment 3: OGLE-III LMC long-period variables (same 150 stars as the v1 notebook).

Four configurations on every star (m = 4, w1):
  v1        : interval='first', ties broken by order of appearance (reproduces the notebook)
  span      : interval='span' (window time span)                        <- v2 default
  span_drop : span, windows containing tied magnitudes removed
  span_gap  : span, windows that straddle an interval > 60 d (seasonal gap) removed

For each: H_p, H_TWPE, C, D_KL, its weight-noise floor CV_w^2(S-1)/2K, and the z-score and
p-value of D_KL against the per-star weight-permutation null. Class differences are tested
with Kruskal-Wallis and pairwise two-sided Mann-Whitney tests, Holm-adjusted.

Outputs: results/ogle_application.csv, results/ogle_stats.txt,
         figs/fig4_ogle_application, figs/figS2_ogle_diagnostics.
Usage: python3 scripts/03_ogle_application.py [--nperm 2000] [--plot-only]
"""
import argparse
import sys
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

M, GAP = 4, 60.0
CONFIGS = {
    "v1": dict(interval="first"),
    "span": dict(interval="span"),
    "span_drop": dict(interval="span", ties="drop"),
    "span_gap": dict(interval="span", max_gap=GAP),
}
OUT = ROOT / "results" / "ogle_application.csv"
STATS = ROOT / "results" / "ogle_stats.txt"
TYPES = list(ogle.TYPES)


def one_star(args):
    k, s, nperm = args
    t, x = s["t"], s["mag"]
    dt = np.diff(t)
    gap_win = twpe.window_max_gap(t, M) > GAP
    row = dict(star=s["id"], type=s["type"], P1=s["P1"], A1=s["A1"], N=len(t),
               cv_dt=dt.std() / dt.mean(), baseline=t[-1] - t[0])
    for name, kw in CONFIGS.items():
        r = twpe.analyze(x, t, M, n_perm=nperm, rng=[7, k], **kw)
        w = twpe.time_weights(t, M, interval=kw["interval"])
        keep = np.ones(len(w), bool)
        if kw.get("ties") == "drop":
            keep &= ~twpe.ordinal_codes(x, M)[1]
        if kw.get("max_gap"):
            keep &= ~gap_win
        wk = w[keep]
        row.update({f"{name}_{q}": r[q] for q in ("H_p", "H_tw", "C_p", "C_tw", "D_KL", "D_KL_z",
                                                    "D_KL_pval", "K", "S")})
        row[f"{name}_floor"] = twpe.dkl_noise_floor(r["S"], r["K"], wk.std() / wk.mean())
        row[f"{name}_gap_weight"] = w[gap_win].sum() / w.sum()
        row["tie_frac"] = r["tie_frac"]
    row["gap_window_frac"] = gap_win.mean()
    return row


def compute(nperm):
    stars = ogle.load_sample()
    with Pool() as pool:
        rows = pool.map(one_star, [(k, s, nperm) for k, s in enumerate(stars)])
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    return df


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    return adj


def class_tests(df, col):
    groups = [df[df.type == t][col].to_numpy() for t in TYPES]
    lines = [f"{col}: Kruskal-Wallis H={stats.kruskal(*groups).statistic:.2f}, "
             f"p={stats.kruskal(*groups).pvalue:.2e}"]
    pairs = list(combinations(range(3), 2))
    res = [stats.mannwhitneyu(groups[i], groups[j], alternative="two-sided") for i, j in pairs]
    adj = holm([r.pvalue for r in res])
    for (i, j), r, pa in zip(pairs, res, adj):
        rb = 2 * r.statistic / (len(groups[i]) * len(groups[j])) - 1  # rank-biserial
        lines.append(f"    {TYPES[i]:5s} vs {TYPES[j]:5s}: U={r.statistic:6.0f}  r_rb={rb:+.2f}  "
                     f"p_Holm={pa:.2e}")
    return lines


def report(df):
    out = []
    g = df.groupby("type").agg
    out.append("Per-class medians (IQR in brackets are not shown; see CSV)")
    cols = ["N", "cv_dt", "tie_frac", "gap_window_frac", "v1_gap_weight", "span_gap_weight"]
    out.append(df.groupby("type")[cols].median().loc[TYPES].to_string(float_format=lambda v: f"{v:.3f}"))
    for name in CONFIGS:
        out.append(f"\n── {name} ──")
        q = df.groupby("type")[[f"{name}_{c}" for c in ("H_p", "H_tw", "C_tw", "D_KL", "floor",
                                                         "D_KL_z")]].agg(["mean", "std"])
        out.append(q.loc[TYPES].to_string(float_format=lambda v: f"{v:.4f}"))
        frac = df.groupby("type")[f"{name}_D_KL_pval"].apply(lambda p: (p < 0.05).mean()).loc[TYPES]
        out.append("fraction of stars with permutation p < 0.05: " +
                   ", ".join(f"{t} {v:.2f}" for t, v in frac.items()))
        out += class_tests(df, f"{name}_D_KL_z")
        out += class_tests(df, f"{name}_D_KL")
    txt = "\n".join(out)
    STATS.write_text(txt + "\n")
    print(txt)


def plot(df):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    style.use()
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(1, 3, figsize=(style.DOUBLE, 2.6), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    # (a) C-H plane: H_p (open) -> H_TWPE span (filled)
    ax = axes[0]
    Hb, lo, hi = twpe.ch_bounds(M)
    ax.fill_between(Hb, lo, hi, color="#f4f4f4", lw=0, zorder=0)
    ax.plot(Hb, hi, color=style.MUTED, lw=0.6)
    ax.plot(Hb, lo, color=style.MUTED, lw=0.6)
    for t in TYPES:
        c, mk = style.CLS[t]
        q = df[df.type == t]
        for _, r in q.iterrows():
            ax.annotate("", (r.span_H_tw, r.span_C_tw), (r.span_H_p, r.span_C_p),
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.4, alpha=0.5))
        ax.scatter(q.span_H_p, q.span_C_p, marker=mk, s=10, facecolor="white", edgecolor=c, lw=0.7, zorder=3)
        ax.scatter(q.span_H_tw, q.span_C_tw, marker=mk, s=10, color=c, edgecolor="white", lw=0.3, zorder=4)
    ax.set_xlim(0.35, 1.0)
    ax.set_ylim(0, 0.42)
    ax.set_xlabel(r"normalized entropy $H$")
    ax.set_ylabel(r"statistical complexity $C$")
    ax.set_title(r"open: $H_p$; filled: TWPE $w_1$ (span)", loc="left", fontsize=7)
    style.panel_label(ax, "a")

    # (b) z of D_KL by class, v1 vs span
    ax = axes[1]
    ax.axhspan(-2, 2, color="#ececec", lw=0, zorder=0)
    for i, t in enumerate(TYPES):
        c, mk = style.CLS[t]
        for j, (name, fc) in enumerate((("v1", "white"), ("span", c))):
            z = df[df.type == t][f"{name}_D_KL_z"].to_numpy()
            xpos = i + (j - 0.5) * 0.36
            ax.scatter(xpos + rng.uniform(-0.09, 0.09, len(z)), z, marker=mk, s=8, facecolor=fc,
                       edgecolor=c, lw=0.6, alpha=0.85, zorder=3)
            ax.plot([xpos - 0.13, xpos + 0.13], [np.median(z)] * 2, color=style.INK, lw=1.4, zorder=4)
    ax.set_xticks(range(3), TYPES)
    ax.set_yscale("symlog", linthresh=2, linscale=1.0)
    ax.set_yticks([-2, 0, 2, 5, 10, 20, 50])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylabel(r"$z$ of $D_{\rm KL}$ vs weight-permutation null")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", mfc="white", mec=style.MUTED, label="first interval (v1)"),
                       Line2D([], [], marker="o", ls="none", color=style.MUTED, label="window span"),
                       Line2D([], [], color=style.INK, lw=1.4, label="median")],
              loc="lower center", bbox_to_anchor=(0.56, 0.99), ncol=3, fontsize=6,
              handletextpad=0.3, columnspacing=0.8, handlelength=1.4)
    style.panel_label(ax, "b")

    # (c) z (span) vs catalogue period
    ax = axes[2]
    ax.axhspan(-2, 2, color="#ececec", lw=0, zorder=0)
    ax.axvline(365.25, color=style.MUTED, lw=0.6, ls=":")
    for t in TYPES:
        c, mk = style.CLS[t]
        q = df[df.type == t]
        ax.scatter(q.P1, q.span_D_KL_z, marker=mk, s=10, color=c, edgecolor="white", lw=0.3,
                   label=t, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=2, linscale=1.0)
    ax.set_yticks([-2, 0, 2, 5, 10, 20, 50])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(r"catalogue period $P_1$ (d)")
    ax.text(365.25 * 1.06, 0.97, "1 yr", transform=ax.get_xaxis_transform(), fontsize=6,
            color=style.MUTED, va="top")
    ax.legend(loc="upper left", fontsize=6, handletextpad=0.2)
    ax.set_title(r"$z$ (span) against period", loc="left", fontsize=7)
    style.panel_label(ax, "c")
    style.save(fig, "fig4_ogle_application", ROOT / "figs")

    # ── Fig. S2: data-quality diagnostics that the v1 analysis did not report
    fig, axes = plt.subplots(1, 3, figsize=(style.DOUBLE, 2.3), constrained_layout=True)
    ax = axes[0]
    for i, t in enumerate(TYPES):
        c, mk = style.CLS[t]
        v = df[df.type == t].tie_frac.to_numpy() * 100
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, marker=mk, s=8, color=c, alpha=0.8)
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=style.INK, lw=1.4)
    ax.set_xticks(range(3), TYPES)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("windows with tied magnitudes (%)")
    ax.set_title("ties (0.001 mag photometry)", loc="left", fontsize=7)
    style.panel_label(ax, "a")

    ax = axes[1]
    for t in TYPES:
        c, mk = style.CLS[t]
        q = df[df.type == t]
        ax.scatter(q.gap_window_frac * 100, q.v1_gap_weight * 100, marker=mk, s=9, color=c, label=t)
        ax.scatter(q.gap_window_frac * 100, q.span_gap_weight * 100, marker=mk, s=9, facecolor="white",
                   edgecolor=c, lw=0.6)
    xx = np.linspace(0, df.gap_window_frac.max() * 100 * 1.05, 2)
    ax.plot(xx, xx, color=style.MUTED, lw=0.6, ls="--")
    ax.text(xx[1], xx[1] * 1.1, "share = count", fontsize=6, color=style.MUTED, ha="right", va="bottom")
    ax.set_xlabel("windows straddling a gap > 60 d (%)")
    ax.set_ylabel(r"their share of the $w_1$ weight (%)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=style.MUTED, label="first interval (v1)"),
                       Line2D([], [], marker="o", ls="none", mfc="white", mec=style.MUTED, label="window span")],
              loc="center right", fontsize=6)
    ax.set_title("seasonal gaps dominate the weights", loc="left", fontsize=7)
    style.panel_label(ax, "b")

    ax = axes[2]
    for t in TYPES:
        c, mk = style.CLS[t]
        q = df[df.type == t]
        ax.scatter(q.span_floor * 1e3, q.span_D_KL * 1e3, marker=mk, s=9, color=c, label=t)
    lim = np.array([df[["span_floor", "span_D_KL"]].min().min(), df[["span_floor", "span_D_KL"]].max().max()]) * 1e3
    ax.plot(lim, lim, color=style.MUTED, lw=0.6, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(plt.LogLocator(subs=(1, 2, 5)))
        axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(r"noise floor $CV_w^2(S-1)/2K$  ($\times10^{-3}$)")
    ax.set_ylabel(r"observed $D_{\rm KL}$  ($\times10^{-3}$)")
    ax.legend(loc="lower right", fontsize=6, handletextpad=0.2)
    ax.set_title("raw $D_{KL}$ vs its noise floor (span)", loc="left", fontsize=7)
    style.panel_label(ax, "c")
    style.save(fig, "figS2_ogle_diagnostics", ROOT / "figs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nperm", type=int, default=2000)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(OUT) if a.plot_only else compute(a.nperm)
    report(df)
    plot(df)
