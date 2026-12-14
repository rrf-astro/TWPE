"""Experiment 1: does TWPE correct the effect of irregular sampling?

Continuous-time processes are *observed at* Gamma-distributed timestamps with coefficient
of variation CV in [0, 3] (OGLE-III LPV light curves have CV ~ 2.2-4). The target is the
permutation entropy of the same process sampled uniformly at the same mean rate, so the
error of an estimator is  dH = <H_est(irregular)> - <H_p(uniform)>.

The same loop also runs the original notebook's design ("decoupled": values generated on
an index grid, random timestamps attached afterwards) to show that, there, D_KL is pure
weight noise and equals CV_w^2 (S-1) / 2K.

Outputs: results/cadence_bias.csv, figs/fig1_cadence_bias, figs/fig2_dkl_null.
Usage: python3 scripts/01_cadence_bias.py [--nrep 100] [--plot-only]
"""
import argparse
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import twpe  # noqa: E402
from twpe import processes as P, style  # noqa: E402

N, M, NPERM = 2000, 4, 200
CVS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
OGLE_CV = (2.16, 4.07)  # range of sigma/<dt> over the 150 OGLE light curves (v1 Cell 13)
OUT = ROOT / "results" / "cadence_bias.csv"


def one_rep(args):
    proc, rep = args
    gen = P.PROCESSES[proc][0]
    rng = np.random.default_rng([zlib.crc32(proc.encode()), rep])
    x_grid = gen(np.arange(N, dtype=float), rng)
    rows = []
    for cv in CVS:
        t = P.gamma_times(N, cv, rng)
        x = x_grid if cv == 0 else gen(t, rng)
        span = twpe.analyze(x, t, M, interval="span", n_perm=NPERM, rng=rng)
        first = twpe.analyze(x, t, M, interval="first", n_perm=NPERM, rng=rng)
        w2 = twpe.analyze(x, t, M, weight="w2", interval="span")
        dec = twpe.analyze(x_grid, t, M, interval="first", n_perm=NPERM, rng=rng)
        dt = np.diff(t)[:N - M + 1]
        rows.append(dict(
            process=proc, cv=cv, rep=rep,
            H_p=span["H_p"], H_first=first["H_tw"], H_span=span["H_tw"], H_w2=w2["H_tw"],
            C_p=span["C_p"], C_span=span["C_tw"],
            DKL_span=span["D_KL"], z_span=span.get("D_KL_z", np.nan),
            DKL_first=first["D_KL"], z_first=first.get("D_KL_z", np.nan),
            DKL_dec=dec["D_KL"], z_dec=dec.get("D_KL_z", np.nan), S_dec=dec["S"],
            K=dec["K"], cvw_dec=dt.std() / dt.mean() if cv > 0 else 0.0))
    return rows


def compute(nrep):
    tasks = [(p, r) for p in P.PROCESSES for r in range(nrep)]
    with Pool() as pool:
        rows = [row for chunk in pool.imap_unordered(one_rep, tasks, chunksize=4) for row in chunk]
    df = pd.DataFrame(rows).sort_values(["process", "cv", "rep"])
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    return df


def summarize(df):
    truth = df[df.cv == 0].groupby("process").H_p.mean().rename("H_true")
    d = df.join(truth, on="process")
    for k in ("H_p", "H_first", "H_span", "H_w2"):
        d["d_" + k] = d[k] - d.H_true
    dcols = [c for c in d if c.startswith("d_")]
    g = d.groupby(["process", "cv"])
    s = g[dcols + ["DKL_dec", "z_dec", "z_span", "z_first", "S_dec", "K", "cvw_dec"]].mean()
    s = s.join(g[dcols].std().add_suffix("_sd")).reset_index()
    s["DKL_floor"] = twpe.dkl_noise_floor(s.S_dec, s.K, s.cvw_dec)
    return s, truth


def plot(df):
    import matplotlib.pyplot as plt
    style.use()
    s, truth = summarize(df)
    procs = list(P.PROCESSES)

    # ── Fig. 1 (w1 estimators) and Fig. S1 (adds w2, whose error is ~10x larger):
    #    error of each estimator vs cadence irregularity, one panel per process
    for name, keys in (("fig1_cadence_bias", ("Hp", "first", "span")),
                       ("figS1_cadence_bias_w2", ("Hp", "first", "span", "w2"))):
        fig, axes = plt.subplots(1, 4, figsize=(style.DOUBLE, 2.3), constrained_layout=True)
        for ax, proc, lab in zip(axes, procs, "abcd"):
            q = s[s.process == proc]
            ax.axvspan(OGLE_CV[0], 3.1, color="#f2f2f2", lw=0, zorder=0)
            ax.axhline(0, color=style.MUTED, lw=0.6)
            for key in keys:
                col = {"Hp": "d_H_p", "first": "d_H_first", "span": "d_H_span", "w2": "d_H_w2"}[key]
                c, mk, ls, label = style.EST[key]
                y, e = q[col].to_numpy() * 1e3, q[col + "_sd"].to_numpy() * 1e3
                ax.fill_between(q.cv, y - e, y + e, color=c, alpha=0.13, lw=0)
                ax.plot(q.cv, y, color=c, ls=ls, marker=mk, ms=3, label=label)
            ax.set_title(P.PROCESSES[proc][1], loc="left", fontsize=7, color=style.INK)
            ax.set_xlim(0, 3.1)
            ax.set_xticks([0, 1, 2, 3])
            style.panel_label(ax, lab)
            ax.text(OGLE_CV[0] + 0.05, 0.03, "OGLE-III", transform=ax.get_xaxis_transform(),
                    fontsize=6, color=style.MUTED)
        axes[0].set_ylabel(r"$\langle H\rangle - H_p^{\rm uniform}$  ($\times10^{-3}$)")
        fig.supxlabel(r"cadence irregularity $\sigma_{\Delta t}/\langle\Delta t\rangle$  (Gamma intervals, $N=2000$, $m=4$)",
                      fontsize=8)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside upper center", ncol=len(keys))
        style.save(fig, name, ROOT / "figs")

    # ── Fig. 2: D_KL is weight noise in the decoupled design; z-score in the physical one
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.DOUBLE, 2.5), constrained_layout=True)
    for proc in procs:
        c, mk, ls = style.PROC[proc]
        q = s[(s.process == proc) & (s.cv > 0)]
        S = int(round(q.S_dec.mean()))
        a.plot(q.cv, q.DKL_dec * 1e3, ls="none", marker=mk, color=c, ms=4.5, mfc="none", mew=1.1,
               label=f"{proc} (S={S})")
        a.plot(q.cv, q.DKL_floor * 1e3, ls="-", color=style.MUTED, lw=0.8, zorder=0)
        b.plot(q.cv, q.z_span, color=c, marker=mk, ls=ls, ms=3.5, label=proc)
    a.plot([], [], color=style.MUTED, lw=0.8, label=r"prediction $CV_w^2(S-1)/2K$")
    a.set_yscale("log")
    a.set_xlabel(r"$\sigma_{\Delta t}/\langle\Delta t\rangle$")
    a.set_ylabel(r"$D_{\rm KL}\;(\times10^{-3})$")
    a.set_title("v1 design: values on an index grid, timestamps attached afterwards",
                loc="left", fontsize=7)
    a.text(0.98, 0.42, "no free parameters;\nthe three S=24 processes coincide",
           transform=a.transAxes, ha="right", fontsize=6, color=style.MUTED)
    a.legend(loc="lower right")
    style.panel_label(a, "a")
    b.axhspan(-2, 2, color="#f2f2f2", lw=0, zorder=0)
    b.axhline(0, color=style.MUTED, lw=0.6)
    b.set_yscale("symlog", linthresh=2, linscale=1.2)
    b.set_ylim(-2.5, 150)
    b.set_yticks([-2, 0, 2, 5, 10, 20, 50, 100])
    b.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    b.yaxis.set_minor_locator(plt.NullLocator())
    b.set_xlabel(r"$\sigma_{\Delta t}/\langle\Delta t\rangle$")
    b.set_ylabel(r"$z$ of $D_{\rm KL}$ vs weight-permutation null")
    b.set_title(r"process observed at the timestamps (TWPE $w_1$, span)", loc="left", fontsize=7)
    b.text(3.0, -1.6, r"$|z|<2$: indistinguishable from noise", ha="right", fontsize=6,
           color=style.MUTED)
    b.legend(loc="center right", bbox_to_anchor=(1.0, 0.62))
    style.panel_label(b, "b")
    style.save(fig, "fig2_dkl_null", ROOT / "figs")

    pd.set_option("display.width", 200)
    cols = ["process", "cv", "d_H_p", "d_H_first", "d_H_span", "d_H_w2", "DKL_dec", "DKL_floor",
            "z_dec", "z_first", "z_span"]
    print(truth.to_string())
    print(s[cols].to_string(index=False, float_format=lambda v: f"{v:.2e}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrep", type=int, default=100)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(OUT) if a.plot_only else compute(a.nrep)
    plot(df)
