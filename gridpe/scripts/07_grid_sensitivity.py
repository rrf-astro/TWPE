"""Experiment 7: sensitivity analysis of grid PE.

Simulations (truth H*(Delta) from results/grid_pe_truth.csv, written by 05_grid_pe.py):
  S1  timing tolerance eps = 0.05-0.4 Delta: bias from the jitter accepted inside a node
      (N = 20000, so the finite-sample bias is small), Delta = 1 and 2 <dt>, CV = 1 and 3.
  S2  number of grid offsets (1, 4, 8, 16) at eps = 0.25 Delta: spread of the estimate (N = 2000).
OGLE-III, 150 stars, Delta = 3, 8, 20 d (base: m = 3, eps = 0.25 Delta, 8 offsets, ties kept):
  S3  one parameter changed at a time: eps 0.1/0.4, offsets 1/4/16, tied windows dropped,
      m = 4/5. Median H per class and fraction of stars with z > 2 against the shuffle null.
  S4  red-noise null: OU + photometric noise fitted to each star by maximum likelihood,
      surrogates at the same times, quantized to 0.001 mag. Calibrated first on synthetic OU
      light curves placed on the real cadences (false-positive rate).
  S5  split-half stability: H from the first and second half of each light curve, raw and
      finite-sample corrected (the halves have about half the windows of the full curve).
  S6  photometric noise: magnitudes perturbed by their reported errors.

Outputs: results/sens_*.csv, results/sensitivity_grid_stats.txt,
         figs/fig9_grid_sensitivity_sim, figs/fig10_grid_sensitivity_ogle, figs/fig11_rednoise_null.
Usage: python3 scripts/07_grid_sensitivity.py [--nrep 50] [--nnull 50] [--plot-only]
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
from twpe import ogle, processes as P, style, surrogates  # noqa: E402

RES, FIGS = ROOT / "results", ROOT / "figs"
TYPES = list(ogle.TYPES)
BASE = dict(m=3, eps=0.25, n_off=8, ties="stable")
CONFIGS = {"base": {}, "eps 0.1": dict(eps=0.1), "eps 0.4": dict(eps=0.4),
           "1 offset": dict(n_off=1), "4 offsets": dict(n_off=4), "16 offsets": dict(n_off=16),
           "ties dropped": dict(ties="drop"), "m = 4": dict(m=4), "m = 5": dict(m=5)}
D_OGLE = [3.0, 8.0, 20.0]
D_RED = [2.0, 3.0, 5.0, 8.0, 13.0, 20.0, 30.0, 50.0]
SIM_EPS, SIM_OFF, SIM_D, SIM_CV = [0.05, 0.1, 0.25, 0.4], [1, 4, 8, 16], [1.0, 2.0], [1.0, 3.0]


def gpe(x, t, delta, m=3, eps=0.25, n_off=8, ties="stable"):
    try:
        H, _, K = twpe.grid_pe(x, t, m, delta=delta, eps=eps * delta, n_offsets=n_off, ties=ties)
    except ValueError:
        return np.nan, 0
    return H, K


def z_against(H, null):
    null = np.asarray(null)
    null = null[np.isfinite(null)]
    sd = null.std()
    return (null.mean() - H) / sd if sd > 0 and np.isfinite(H) else np.nan


# ─────────────────────────────────────────────────────────────────────────────
# Simulations
# ─────────────────────────────────────────────────────────────────────────────

def sim_rep(args):
    proc, rep = args
    gen = P.PROCESSES[proc][0]
    rng = np.random.default_rng([zlib.crc32(proc.encode()), rep, 7])
    rows = []
    for cv in SIM_CV:
        t = P.gamma_times(20000, cv, rng)
        x = gen(t, rng)
        for d in SIM_D:
            for e in SIM_EPS:
                H, K = gpe(x, t, d, m=4, eps=e, n_off=4)
                rows.append(dict(part="S1", process=proc, cv=cv, delta=d, eps=e, n_off=4, rep=rep, H=H, K=K))
        t, x = t[:2000], x[:2000]
        for n_off in SIM_OFF:
            H, K = gpe(x, t, 2.0, m=4, eps=0.25, n_off=n_off)
            rows.append(dict(part="S2", process=proc, cv=cv, delta=2.0, eps=0.25, n_off=n_off, rep=rep, H=H, K=K))
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# OGLE
# ─────────────────────────────────────────────────────────────────────────────

def ogle_star(s, nnull):
    rng = np.random.default_rng(zlib.crc32(s["id"].encode()) + 7)
    t, x, err = s["t"], s["mag"], s["err"]
    info = dict(star=s["id"], type=s["type"], P1=s["P1"])
    rows = []
    # S3: one parameter at a time, shuffle null
    for name, ch in CONFIGS.items():
        kw = dict(BASE, **ch)
        for d in D_OGLE:
            H, K = gpe(x, t, d, **kw)
            null = [gpe(rng.permutation(x), t, d, **kw)[0] for _ in range(nnull)] if K else []
            rows.append(dict(info, part="S3", config=name, delta=d, H=H, K=K, z=z_against(H, null)))
    # S4: red-noise null (and the shuffle null on the same scales, for comparison)
    fit = surrogates.fit_ou(t, x, err)
    sur = surrogates.ou_surrogates(t, err, fit, nnull, rng)
    for d in D_RED:
        H, K = gpe(x, t, d)
        red = [gpe(y, t, d)[0] for y in sur]
        shuf = [gpe(rng.permutation(x), t, d)[0] for _ in range(nnull)]
        rows.append(dict(info, part="S4", config="data", delta=d, H=H, K=K, z_red=z_against(H, red),
                         z=z_against(H, shuf), tau=fit["tau"], sigma=np.sqrt(fit["s2"]),
                         tau_at_edge=fit["tau_at_edge"]))
    # S4 calibration: a synthetic OU star on this star's cadence and errors
    tau0 = float(np.exp(rng.uniform(np.log(2.0), np.log(300.0))))
    y0 = 17.0 + 0.1 * P.ou(t, tau0, rng) + err * rng.standard_normal(len(t))
    y0 = np.round(y0, 3)
    f0 = surrogates.fit_ou(t, y0, err)
    sur0 = surrogates.ou_surrogates(t, err, f0, nnull, rng)
    for d in D_RED:
        H, K = gpe(y0, t, d)
        rows.append(dict(info, part="S4", config="OU calibration", delta=d, H=H, K=K,
                         z_red=z_against(H, [gpe(y, t, d)[0] for y in sur0]), tau=f0["tau"], tau_true=tau0))
    # S5: split-half (by time)
    half = t < np.median(t)
    for d in D_OGLE:
        for name, sel in (("first half", half), ("second half", ~half)):
            H, Hc, K, _ = twpe.grid_pe_corrected(x[sel], t[sel], 3, delta=d, eps=0.25 * d, n_offsets=8,
                                                 n_cal=20, rng=rng)
            rows.append(dict(info, part="S5", config=name, delta=d, H=H, H_corr=Hc, K=K))
    # S6: photometric noise
    for d in D_OGLE:
        Hs = [gpe(np.round(x + err * rng.standard_normal(len(x)), 3), t, d)[0] for _ in range(20)]
        rows.append(dict(info, part="S6", config="perturbed", delta=d, H=gpe(x, t, d)[0],
                         H_pert_mean=np.nanmean(Hs), H_pert_sd=np.nanstd(Hs)))
    return rows


def compute(nrep, nnull):
    with Pool() as pool:
        sim = [r for c in pool.imap_unordered(sim_rep, [(p, r) for p in P.PROCESSES for r in range(nrep)])
               for r in c]
        obs = [r for c in pool.imap_unordered(partial(ogle_star, nnull=nnull), ogle.load_sample())
               for r in c]
    sim, obs = pd.DataFrame(sim), pd.DataFrame(obs)
    sim.to_csv(RES / "sens_sim.csv", index=False)
    obs.to_csv(RES / "sens_ogle.csv", index=False)
    return sim, obs


# ─────────────────────────────────────────────────────────────────────────────
# Summaries and figures
# ─────────────────────────────────────────────────────────────────────────────

def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    adj[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    return adj


def class_p(q):
    g = [q[q.type == t].H.dropna().to_numpy() for t in TYPES]
    pairs = list(combinations(range(3), 2))
    return dict(zip([f"{TYPES[i]}-{TYPES[j]}" for i, j in pairs],
                    holm([stats.mannwhitneyu(g[i], g[j]).pvalue for i, j in pairs])))


def summarize(sim, obs, truth):
    out = []
    s1 = sim[sim.part == "S1"].merge(truth, on=["process", "delta"])
    s1["err"] = s1.H - s1.H_true
    t1 = s1.groupby(["process", "cv", "delta", "eps"]).agg(bias=("err", "mean"), sd=("err", "std"),
                                                           K=("K", "mean")).reset_index()
    out += ["S1  simulation, N = 20000, m = 4, 4 offsets: error x1e3 vs eps (rows: process, CV, Delta)",
            (t1.assign(bias=1e3 * t1.bias).pivot_table(index=["process", "cv", "delta"], columns="eps",
                                                       values="bias")).round(1).to_string(), ""]
    s2 = sim[sim.part == "S2"].merge(truth, on=["process", "delta"])
    s2["err"] = s2.H - s2.H_true
    t2 = s2.groupby(["process", "cv", "n_off"]).agg(bias=("err", "mean"), sd=("err", "std"),
                                                    rmse=("err", lambda e: np.sqrt((e ** 2).mean())))
    out += ["S2  simulation, N = 2000, m = 4, Delta = 2, eps = 0.25: sd x1e3 vs number of offsets",
            (1e3 * t2.sd).unstack("n_off").round(1).to_string(), ""]

    s3 = obs[obs.part == "S3"]
    t3 = s3.groupby(["config", "delta", "type"]).agg(H=("H", "median"), sig=("z", lambda z: (z > 2).mean()),
                                                     K=("K", "median"))
    out += ["S3  OGLE, one parameter changed at a time: median H | fraction z > 2 | median K",
            t3.unstack("type").reindex(list(CONFIGS), level=0).round(3).to_string(), ""]
    out.append("    class differences (Mann-Whitney, Holm) per configuration and Delta: max p over the 3 pairs")
    for name in CONFIGS:
        ps = [max(class_p(s3[(s3.config == name) & (s3.delta == d)]).values()) for d in D_OGLE]
        rho = [stats.spearmanr(*s3[s3.delta == d].pivot(index="star", columns="config", values="H")
                               [["base", name]].dropna().to_numpy().T).statistic for d in D_OGLE]
        out.append(f"    {name:13s} max p_Holm = " + ", ".join(f"{p:.1e}" for p in ps)
                   + "   Spearman vs base = " + ", ".join(f"{r:.3f}" for r in rho))
    out.append("")

    s4 = obs[obs.part == "S4"]
    cal = s4[s4.config == "OU calibration"]
    out += ["S4  red-noise null. Calibration (synthetic OU on the 150 real cadences): fraction z > 2 per Delta",
            "    " + ", ".join(f"{d:g} d: {(g.z_red > 2).mean():.3f}" for d, g in cal.groupby("delta")),
            "    fitted/true tau, median: %.2f" % np.median(cal.groupby("star").tau.first()
                                                         / cal.groupby("star").tau_true.first())]
    dat = s4[s4.config == "data"]
    t4 = dat.groupby(["delta", "type"]).agg(shuffle=("z", lambda z: (z > 2).mean()),
                                            red=("z_red", lambda z: (z > 2).mean()))
    thr = np.quantile(cal.z_red.dropna(), 1 - stats.norm.sf(2))  # same false-positive rate as z > 2 under N(0,1)
    t4 = t4.join(dat.groupby(["delta", "type"]).z_red.apply(lambda z: (z > thr).mean()).rename("red_calibrated"))
    out += [f"    calibrated threshold: z > {thr:.2f} gives the nominal {stats.norm.sf(2):.3f} false-positive rate",
            "    data: fraction of stars with z > 2 (shuffle, red-noise) and z > threshold (red-noise, calibrated)",
            t4.unstack("type").round(2).to_string(),
            "    fitted OU tau (d), median per class: "
            + ", ".join(f"{t}: {dat[dat.type == t].groupby('star').tau.first().median():.0f}" for t in TYPES),
            "    fits with tau at the grid edge: %d of 150" % dat.groupby("star").tau_at_edge.first().sum(), ""]

    full = obs[(obs.part == "S3") & (obs.config == "base")].set_index(["star", "delta"]).H
    s5f = obs[obs.part == "S5"].assign(full=lambda q: full.reindex(list(zip(q.star, q.delta))).to_numpy())
    out.append("S5b finite-sample correction on the halves: median (H_half - H_full) x1e3, raw vs corrected")
    for d in D_OGLE:
        q = s5f[s5f.delta == d]
        out.append(f"    Delta = {d:g} d: raw {1e3 * np.median(q.H - q.full):+.1f}, "
                   f"corrected {1e3 * np.median(q.H_corr - q.full):+.1f}  (median K per half {q.K.median():.0f})")
    s5 = obs[obs.part == "S5"].pivot_table(index=["star", "type", "delta"], columns="config", values="H").reset_index()
    out.append("S5  split-half stability (m = 3, base): Spearman first vs second half; median |difference|")
    for d in D_OGLE:
        q = s5[s5.delta == d].dropna()
        out.append(f"    Delta = {d:g} d: rho = {stats.spearmanr(q['first half'], q['second half']).statistic:.3f}, "
                   f"median |dH| = {np.median(np.abs(q['first half'] - q['second half'])):.3f}; "
                   + ", ".join(f"{k} p={v:.1e}" for k, v in class_p(q.assign(H=q['first half'])).items()))
    out.append("")

    s6 = obs[obs.part == "S6"]
    out.append("S6  photometric noise: median sd(H) under perturbation vs between-star IQR of H within class")
    for d in D_OGLE:
        q = s6[s6.delta == d]
        out.append(f"    Delta = {d:g} d: " + ", ".join(
            f"{t}: sd {q[q.type == t].H_pert_sd.median():.3f} / IQR "
            f"{np.subtract(*np.nanpercentile(q[q.type == t].H, [75, 25])):.3f}, "
            f"shift {np.median(q[q.type == t].H_pert_mean - q[q.type == t].H):+.3f}" for t in TYPES))
    text = "\n".join(out) + "\n"
    (RES / "sensitivity_grid_stats.txt").write_text(text)
    print(text)
    return t1, t2, s3, dat, cal, s5, s6


def plot(sim, obs):
    import matplotlib.pyplot as plt
    style.use()
    truth = pd.read_csv(RES / "grid_pe_truth.csv")
    t1, t2, s3, dat, cal, s5, s6 = summarize(sim, obs, truth)
    procs = list(P.PROCESSES)

    # ── Fig. 9: simulations
    fig, axes = plt.subplots(1, 3, figsize=(style.DOUBLE, 2.4), constrained_layout=True)
    kmin = 5 * 24  # K < 5 m! (m = 4): finite-sample regime, drawn with open markers
    for ax, (cv, d), lab in zip(axes[:2], ((1.0, 2.0), (3.0, 2.0)), "ab"):
        ax.axhline(0, color=style.MUTED, lw=0.6)
        for proc in procs:
            c, mk, ls = style.PROC[proc]
            q = t1[(t1.process == proc) & (t1.cv == cv) & (t1.delta == d)]
            ax.errorbar(q.eps, q.bias * 1e3, yerr=q.sd * 1e3, color=c, marker="none", ls=ls,
                        capsize=1.5, lw=1.1)
            few = q.K < kmin
            ax.plot(q.eps[~few], q.bias[~few] * 1e3, marker=mk, color=c, ls="none", ms=4, label=proc)
            ax.plot(q.eps[few], q.bias[few] * 1e3, marker=mk, color=c, mfc="white", ls="none", ms=4)
        kk = t1[(t1.cv == cv) & (t1.delta == d)].groupby("eps").K.mean()
        for e, k in kk.items():
            ax.text(e, 1.02, f"K={k:.0f}", transform=ax.get_xaxis_transform(), ha="center", fontsize=5.5,
                    color=style.MUTED)
        ax.set_xticks(SIM_EPS); ax.set_xticklabels(["0.05", ".1", ".25", ".4"])
        ax.set_xlabel(r"tolerance $\varepsilon/\Delta$")
        ax.set_title(rf"$\Delta={d:g}\langle\Delta t\rangle$, CV = {cv:g}, N = 20000", loc="left",
                     fontsize=8.5, pad=11)
        style.panel_label(ax, lab, y=1.07)
    axes[0].set_ylabel(r"$\langle H\rangle - H^*(\Delta)$  ($\times10^{-3}$)")
    axes[1].legend(loc="lower right", fontsize=7.5, title="open: K < 5 m!", title_fontsize=7.5)
    ax = axes[2]
    for proc in procs:
        c, mk, ls = style.PROC[proc]
        q = t2.reset_index()
        q = q[(q.process == proc) & (q.cv == 3.0)]
        ax.plot(q.n_off, q.sd * 1e3, color=c, marker=mk, ls=ls, ms=3.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIM_OFF); ax.set_xticklabels([str(n) for n in SIM_OFF]); ax.minorticks_off()
    ax.set_xlabel("grid offsets")
    ax.set_ylabel(r"sd  ($\times10^{-3}$)")
    ax.set_title(r"$\Delta=2\langle\Delta t\rangle$, CV = 3, N = 2000", loc="left", fontsize=8.5)
    style.panel_label(ax, "c")
    style.save(fig, "fig9_grid_sensitivity_sim", FIGS)

    # ── Fig. 10: OGLE parameter sensitivity, split-half, photometric noise
    fig, axes = plt.subplots(1, 3, figsize=(style.DOUBLE, 2.7), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.5, 1, 1]))
    ax = axes[0]
    names = list(CONFIGS)
    q = s3[s3.delta == 8.0].groupby(["config", "type"]).H.median().unstack("type").reindex(names)
    y = np.arange(len(names))[::-1]
    for t, dy in zip(TYPES, (-0.2, 0, 0.2)):
        c, mk = style.CLS[t]
        ax.plot(q[t], y + dy, marker=mk, color=c, ls="none", ms=4, label=t)
        lo = s3[(s3.delta == 8.0) & (s3.type == t)].groupby("config").H.quantile(0.25).reindex(names)
        hi = s3[(s3.delta == 8.0) & (s3.type == t)].groupby("config").H.quantile(0.75).reindex(names)
        ax.hlines(y + dy, lo, hi, color=c, lw=1)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"$H(\Delta=8$ d) (median, IQR)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=7.5)
    style.panel_label(ax, "a")
    ax = axes[1]
    q = s5[s5.delta == 8.0]
    for t in TYPES:
        c, mk = style.CLS[t]
        r = q[q.type == t]
        ax.scatter(r["first half"], r["second half"], marker=mk, s=9, color=c, label=t)
    lim = [0.3, 1.02]
    ax.plot(lim, lim, color=style.MUTED, lw=0.6, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xticks([0.4, 0.6, 0.8, 1.0]); ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    rho = stats.spearmanr(q["first half"], q["second half"], nan_policy="omit").statistic
    ax.set_title(rf"halves, $\Delta=8$ d, $\rho_S$={rho:.2f}", loc="left", fontsize=8.5)
    ax.set_xlabel("H, first half"); ax.set_ylabel("H, second half")
    style.panel_label(ax, "b")
    ax = axes[2]
    q = s6[s6.delta == 8.0]
    for t in TYPES:
        c, mk = style.CLS[t]
        r = q[q.type == t]
        ax.errorbar(r.H, r.H_pert_mean, yerr=r.H_pert_sd, fmt=mk, color=c, ms=2.5, lw=0.6, capsize=0)
    ax.plot(lim, lim, color=style.MUTED, lw=0.6, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xticks([0.4, 0.6, 0.8, 1.0]); ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    ax.set_title(r"+ phot. errors, $\Delta=8$ d", loc="left", fontsize=8.5)
    ax.set_xlabel("H, data"); ax.set_ylabel("H, perturbed")
    style.panel_label(ax, "c")
    style.save(fig, "fig10_grid_sensitivity_ogle", FIGS)

    # ── Fig. 11: red-noise null
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.DOUBLE * 0.8, 2.5), constrained_layout=True)
    z = cal.z_red.dropna()
    a.hist(z.clip(-5, 5), bins=np.linspace(-5, 5, 41), density=True, color="#bbbbbb", lw=0)
    zz = np.linspace(-5, 5, 200)
    a.plot(zz, stats.norm.pdf(zz), color=style.INK, lw=1, label="N(0, 1)")
    a.axvline(2, color=style.MUTED, lw=0.6, ls="--")
    a.set_title(f"synthetic OU: P(z>2) = {(z > 2).mean():.3f}", loc="left", fontsize=8.5)
    a.set_xlabel(r"$z$ (red-noise null)")
    a.set_ylabel("density")
    a.legend(loc="upper left", fontsize=7.5)
    style.panel_label(a, "a")
    for t in TYPES:
        c, mk = style.CLS[t]
        g = dat[dat.type == t].groupby("delta")
        b.plot(D_RED, g.z.apply(lambda v: (v > 2).mean()) * 100, color=c, marker=mk, ls=":", ms=3, lw=1)
        b.plot(D_RED, g.z_red.apply(lambda v: (v > 2).mean()) * 100, color=c, marker=mk, ls="-", ms=3.5, label=t)
    fpr = (z > 2).mean() * 100
    b.axhline(fpr, color=style.MUTED, lw=0.8, ls="--")
    b.text(49, fpr + 1.5, f"false-positive rate {fpr:.1f}%", fontsize=7.5, color=style.MUTED, ha="right")
    b.plot([], [], color=style.MUTED, ls=":", label="shuffle null")
    b.plot([], [], color=style.MUTED, ls="-", label="red-noise null")
    b.set_xscale("log")
    b.set_xticks([2, 5, 10, 20, 50]); b.set_xticklabels(["2", "5", "10", "20", "50"]); b.minorticks_off()
    b.set_ylim(0, 103)
    b.set_xlabel(r"scale $\Delta$ (d)")
    b.set_ylabel(r"stars with $z>2$ (%)")
    b.legend(loc="lower center", bbox_to_anchor=(0.6, 1.02), ncol=3, fontsize=7.5, handlelength=1.6, columnspacing=0.6, handletextpad=0.4)
    style.panel_label(b, "b")
    style.save(fig, "fig11_rednoise_null", FIGS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrep", type=int, default=50)
    ap.add_argument("--nnull", type=int, default=50)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if a.plot_only:
        plot(pd.read_csv(RES / "sens_sim.csv"), pd.read_csv(RES / "sens_ogle.csv"))
    else:
        plot(*compute(a.nrep, a.nnull))
