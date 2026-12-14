"""Experiment 5: permutation entropy at a fixed time scale by nearest-node regularization.

The target of an irregularly sampled estimate is H*(Delta): the PE of the process at a fixed
scale Delta (windows of m values Delta apart). grid_pe reads it from the irregular samples by
keeping only windows of m consecutive grid nodes that each have an observation within eps
(eps = 0.25 Delta, 4 grid offsets). Two questions:

A. Consistency. Does the estimate converge to H*(Delta) as the series grows? Processes of
   Experiment 1, Gamma cadences with CV = 1 and 3, N = 2000 and 20000, Delta = 1, 2, 4 <dt>.
   H*(Delta) is the PE of a 2e5-point regular series with step Delta (finite-sample bias
   ~1e-4). H_p and TWPE (w1, span) are shown against H*(<dt>) for reference. grid PE is
   reported raw and with the finite-sample correction of twpe.grid_pe_corrected.
B. Exact check. OU (tau_c = <dt>) at m = 3, where H*(Delta) is known in closed form, over a
   range of Delta.

Outputs: results/grid_pe*.csv, figs/fig6_grid_pe, figs/fig7_grid_pe_ou.
Usage: python3 scripts/05_grid_pe.py [--nrep 100] [--plot-only]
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

M, N_REF, N_OFF, EPS = 4, 200_000, 4, 0.25
NS, CVS, DELTAS = (2000, 20000), (1.0, 3.0), (1.0, 2.0, 4.0)
DELTAS_OU = np.round(np.logspace(np.log10(0.3), np.log10(5.0), 8), 3)
RES = ROOT / "results"
OUT, OUT_OU, OUT_TRUTH = RES / "grid_pe.csv", RES / "grid_pe_ou.csv", RES / "grid_pe_truth.csv"
NSTYLE = {2000: ("#009E73", "v", "--"), 20000: ("#D55E00", "o", "-")}  # distinct from EST colors


def truth():
    rows = []
    for proc, (gen, _) in P.PROCESSES.items():
        rng = np.random.default_rng([zlib.crc32(proc.encode()), 999])
        for d in DELTAS:
            H, _ = twpe.permutation_entropy(gen(np.arange(float(N_REF)) * d, rng), M)
            rows.append(dict(process=proc, delta=d, H_true=H))
    return pd.DataFrame(rows)


def _grid(x, t, m, d, rng):
    """Raw and finite-sample-corrected grid PE (Miller-Madow on K_eff, 20 calibration shuffles)."""
    try:
        H, Hc, K, _ = twpe.grid_pe_corrected(x, t, m, delta=d, eps=EPS * d, n_offsets=N_OFF,
                                             n_cal=20, rng=rng)
    except ValueError:
        H, Hc, K = np.nan, np.nan, 0
    return H, Hc, K


def one_rep(args):
    proc, rep = args
    gen = P.PROCESSES[proc][0]
    rng = np.random.default_rng([zlib.crc32(proc.encode()), rep, 5])
    rows = []
    for N in NS:
        for cv in CVS:
            t = P.gamma_times(N, cv, rng)
            x = gen(t, rng)
            base = dict(process=proc, N=N, cv=cv, rep=rep)
            rows.append(dict(base, est="H_p", delta=1.0, H=twpe.permutation_entropy(x, M)[0], K=N - M + 1))
            rows.append(dict(base, est="span", delta=1.0, H=twpe.twpe(x, t, M, interval="span")[0], K=N - M + 1))
            for d in DELTAS:
                H, Hc, K = _grid(x, t, M, d, rng)
                rows.append(dict(base, est="grid", delta=d, H=H, K=K))
                rows.append(dict(base, est="grid_corr", delta=d, H=Hc, K=K))
    return rows


def one_ou(args):
    N, cv, rep = args
    rng = np.random.default_rng([31, N, int(cv * 10), rep])
    t = P.gamma_times(N, cv, rng)
    x = P.ou(t, 1.0, rng)
    rows = [dict(N=N, cv=cv, rep=rep, est="H_p", delta=np.nan, H=twpe.permutation_entropy(x, 3)[0])]
    for d in DELTAS_OU:
        H, Hc, K = _grid(x, t, 3, d, rng)
        rows.append(dict(N=N, cv=cv, rep=rep, est="grid", delta=d, H=H, K=K))
        rows.append(dict(N=N, cv=cv, rep=rep, est="grid_corr", delta=d, H=Hc, K=K))
    return rows


def exact_ou_m3(delta):
    r = np.exp(-np.atleast_1d(np.asarray(delta, float)))
    return twpe.shannon(np.stack([P.gaussian_pattern_probs_m3(ri, ri * ri) for ri in r]))


def compute(nrep):
    tr = truth()
    with Pool() as pool:
        rows = [x for c in pool.imap_unordered(one_rep, [(p, r) for p in P.PROCESSES for r in range(nrep)],
                                               chunksize=2) for x in c]
        ou = [x for c in pool.imap_unordered(one_ou, [(N, 3.0, r) for N in NS for r in range(nrep)],
                                             chunksize=4) for x in c]
    df, dou = pd.DataFrame(rows), pd.DataFrame(ou)
    RES.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False); dou.to_csv(OUT_OU, index=False); tr.to_csv(OUT_TRUTH, index=False)
    return df, dou, tr


def summarize(df, tr):
    d = df.merge(tr, on=["process", "delta"])
    d["err"] = d.H - d.H_true
    d["frac"] = d.K / ((d.N - M + 1) * np.where(d.est.str.startswith("grid"), N_OFF, 1))
    return d.groupby(["process", "N", "cv", "est", "delta"]).agg(
        bias=("err", "mean"), sd=("err", "std"), rmse=("err", lambda e: np.sqrt((e ** 2).mean())),
        K=("K", "mean"), frac=("frac", "mean"), n_nan=("H", lambda h: h.isna().sum())).reset_index()


def plot(df, dou, tr):
    import matplotlib.pyplot as plt
    style.use()
    s = summarize(df, tr)
    procs = list(P.PROCESSES)

    # ── Fig. 6: error of grid PE vs Delta (two N), and of H_p / TWPE at Delta = <dt>, CV = 3
    fig, axes = plt.subplots(1, 4, figsize=(style.DOUBLE, 2.4), constrained_layout=True)
    for ax, proc, lab in zip(axes, procs, "abcd"):
        q = s[(s.process == proc) & (s.cv == 3.0)]
        ax.axhline(0, color=style.MUTED, lw=0.6)
        for N, (c, mk, ls) in NSTYLE.items():
            g = q[(q.est == "grid") & (q.N == N)]
            ax.errorbar(g.delta, g.bias * 1e3, yerr=g.sd * 1e3, color=c, marker=mk, ls=ls, ms=3.5,
                        capsize=1.5, lw=1.1, label=f"grid PE, N = {N}")
            g = q[(q.est == "grid_corr") & (q.N == N)]
            ax.plot(g.delta, g.bias * 1e3, color=c, marker=mk, mfc="white", ls=":", ms=3.5, lw=1,
                    label=f"grid PE, finite-sample corrected, N = {N}")
            for est, key, dx in (("H_p", "Hp", -0.12), ("span", "span", 0.12)):
                r = q[(q.est == est) & (q.N == N)].iloc[0]
                ec, emk = style.EST[key][:2]
                ax.plot(1 + dx, r.bias * 1e3, marker=emk, color=ec, ms=4,
                        mfc=ec if N == 20000 else "white", ls="none")
        ax.set_xscale("log")
        ax.set_xticks(DELTAS)
        ax.set_xticklabels([f"{d:g}" for d in DELTAS])
        ax.minorticks_off()
        ax.set_title(P.PROCESSES[proc][1], loc="left", fontsize=7)
        style.panel_label(ax, lab)
    axes[0].set_ylabel(r"$\langle H\rangle - H^*(\Delta)$  ($\times10^{-3}$)")
    fig.supxlabel(r"target scale $\Delta/\langle\Delta t\rangle$  (Gamma intervals, CV = 3, $m=4$, "
                  r"$\varepsilon=0.25\Delta$)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    for key, label in (("Hp", r"$H_p$ at $\Delta=\langle\Delta t\rangle$"),
                       ("span", r"TWPE $w_1$ span at $\Delta=\langle\Delta t\rangle$")):
        h.append(plt.Line2D([], [], color=style.EST[key][0], marker=style.EST[key][1], ls="none", ms=4))
        l.append(label)
    h.append(plt.Line2D([], [], color=style.MUTED, marker="o", mfc="white", ls="none", ms=4))
    l.append("open: N = 2000, filled: N = 20000")
    fig.legend(h, l, loc="outside upper center", ncol=3, fontsize=6.5)
    style.save(fig, "fig6_grid_pe", ROOT / "figs")

    # ── Fig. 7: OU at m = 3 against the exact curve; fraction of windows kept
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.DOUBLE * 0.75, 2.5), constrained_layout=True)
    dd = np.logspace(np.log10(0.25), np.log10(6), 200)
    a.plot(dd, exact_ou_m3(dd), color=style.INK, lw=1.0, label=r"exact $H^*(\Delta)$")
    for N, (c, mk, ls) in NSTYLE.items():
        g = dou[(dou.N == N) & (dou.est == "grid")].groupby("delta").H
        a.errorbar(g.mean().index, g.mean(), yerr=g.std(), color=c, marker=mk, ls=ls, ms=3,
                   lw=1, capsize=1.5, label=f"grid PE, N = {N}")
        g = dou[(dou.N == N) & (dou.est == "grid_corr")].groupby("delta").H.mean()
        a.plot(g.index, g, color=c, marker=mk, mfc="white", ls=":", ms=3, lw=1,
               label=f"corrected, N = {N}")
    hp = dou[dou.est == "H_p"].H.mean()
    a.axhline(hp, color=style.MUTED, lw=0.9, ls=":")
    a.text(5.5, hp - 0.002, r"$H_p$ (N = 2000 and 20000)", fontsize=6, color=style.MUTED, ha="right", va="top")
    a.set_xscale("log")
    a.set_xticks([0.3, 0.5, 1, 2, 5])
    a.set_xticklabels(["0.3", "0.5", "1", "2", "5"])
    a.minorticks_off()
    a.set_xlabel(r"scale $\Delta/\langle\Delta t\rangle$  (OU, $\tau_c=\langle\Delta t\rangle$, CV = 3, $m=3$)")
    a.set_ylabel("normalized entropy")
    a.legend(loc="lower right", fontsize=6)
    style.panel_label(a, "a")

    for cv, ls in ((1.0, "--"), (3.0, "-")):
        g = s[(s.est == "grid") & (s.cv == cv) & (s.N == 2000)].groupby("delta").frac.mean()
        b.plot(g.index, g * 100, color=style.INK if cv == 3 else style.MUTED, marker="o", ls=ls, ms=3.5,
               label=f"CV = {cv:g}")
    b.set_xscale("log")
    b.set_xticks(DELTAS)
    b.set_xticklabels([f"{d:g}" for d in DELTAS])
    b.minorticks_off()
    b.set_ylim(0, None)
    b.set_xlabel(r"target scale $\Delta/\langle\Delta t\rangle$  ($m=4$, $\varepsilon=0.25\Delta$)")
    b.set_ylabel(r"complete grid windows (% of nodes)")
    b.legend(loc="upper left", fontsize=6)
    style.panel_label(b, "b")
    style.save(fig, "fig7_grid_pe_ou", ROOT / "figs")

    pd.set_option("display.width", 200)
    t = s.copy()
    t[["bias", "sd", "rmse"]] *= 1e3
    print(t.round({"bias": 1, "sd": 1, "rmse": 1, "K": 0, "frac": 3}).to_string(index=False))
    g = dou[dou.est.str.startswith("grid")].groupby(["est", "N", "delta"]).agg(mean=("H", "mean"), sd=("H", "std"),
                                                           K=("K", "mean")).reset_index()
    g["exact"] = exact_ou_m3(g.delta.to_numpy())
    g["bias_x1e3"] = (g["mean"] - g.exact) * 1e3
    print("\nOU m=3, CV=3:\n" + g.round(4).to_string(index=False))
    print("H_p (m=3):", dou[dou.est == "H_p"].groupby("N").H.mean().round(4).to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrep", type=int, default=100)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if a.plot_only:
        plot(pd.read_csv(OUT), pd.read_csv(OUT_OU), pd.read_csv(OUT_TRUTH))
    else:
        plot(*compute(a.nrep))
