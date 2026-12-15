"""Experiment 8: grid PE on the real OGLE cadences, with signal-dependent sampling.

Condition 2 of the referee split. The consistency experiment (script 05) uses i.i.d. Gamma
cadences and signal-independent sampling. Here each of the 150 OGLE light curves lends its
real timestamps (seasonal gaps, nightly clusters), a known signal is observed at those
timestamps, and grid PE is asked to recover the scale-fixed target H*(Delta). Two things the
earlier experiment did not test:

  * a chaotic signal (Lorenz x), not only linear-Gaussian processes, at m = 3 and 4;
  * sampling that depends on the signal -- a soft detection limit near minimum light, so the
    faintest phases are preferentially dropped (correlated selection), the regime a real
    survey is actually in.

Signals (all evaluated *at* the real timestamps, in days):
  P100, P300 : harmonic_ou (sinusoid P + OU red noise, tau_c = P/10, noise/amp = 0.3) -- LPV toy
  Lorenz     : lorenz_x(KAPPA * t), KAPPA days^-1 chosen so Delta = 8..50 d lands on the
               informative part of H*_Lorenz(Delta)
  OU10, OU40 : OU (tau_c = 10, 40 d) -- the near-H=1 cross-check the coauthor flagged

Modes:
  full   : the signal on every real timestamp (signal-independent sampling)
  detlim : points thinned by a soft logistic detection limit, keep prob sigma((y_lim - y)/s),
           y_lim at the `severity` percentile of the signal, s = SOFT * sd(y); fainter
           (larger y) dropped. Baseline severity SEV0; a scan over SEV_SCAN feeds panel (c).

Target: H*(Delta, m) = PE of a regular series at step Delta (days). periodic/OU from a long
regular grid (regular_truth); Lorenz from one long day-indexed trajectory sampled at stride
Delta (lorenz_truth). OU at m = 3 is also compared to the exact Gaussian value.

Metric: error = grid PE (raw H and corrected Hc) - H*(Delta), mean +/- sd over stars; median
K; fraction of points and of complete grid windows kept under detlim.

Outputs: results/grid_validation_cadence.csv, figs/figS6_grid_validation.
Usage: python3 scripts/08_grid_validation_cadence.py [--nrep 5] [--proto] [--plot-only]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import twpe  # noqa: E402
from twpe import ogle, processes as P, style  # noqa: E402

# ── fixed-scale targets to probe (days) and grid PE defaults ───────────────────
DELTAS = (8, 13, 20, 30, 50)
MS = (3, 4)
EPS_FRAC, N_OFF, N_CAL = 0.25, 8, 20
KAPPA = 0.006           # Lorenz time units per day (spreads H*_Lorenz(Delta) rise over Delta=8..50 d)
SOFT = 0.1              # logistic width = SOFT * sd(signal); soft (not hard) cut
SEV0 = 70               # baseline detection-limit severity (percentile kept ~brighter side)
SEV_SCAN = (50, 70, 90)  # severities for the retention panel (signals P100, Lorenz, m=3)
N_REF, NREP_TRUTH = 200_000, 5          # regular-grid truth for periodic/OU
N_KEEP_L = 20_000                        # kept Lorenz samples per Delta for its truth
OUT = ROOT / "results" / "grid_validation_cadence.csv"

# name -> (generator(t, rng), kind)
SIGNALS = {
    "P100":   (lambda t, rng: P.harmonic_ou(t, 100.0, amp=1.0, noise=0.3, tau_c=10.0, rng=rng), "periodic"),
    "P300":   (lambda t, rng: P.harmonic_ou(t, 300.0, amp=1.0, noise=0.3, tau_c=30.0, rng=rng), "periodic"),
    "Lorenz": (lambda t, rng: P.lorenz_x(KAPPA * np.asarray(t, float), rng=rng), "chaotic"),
    "OU10":   (lambda t, rng: P.ou(t, 10.0, rng), "ou"),
    "OU40":   (lambda t, rng: P.ou(t, 40.0, rng), "ou"),
}
SIG_ID = {name: i for i, name in enumerate(SIGNALS)}   # fixed integer per signal (python's hash() of a str changes between runs)
SCAN_SIGNALS = ("P100", "Lorenz")        # signals carried through the severity scan
COL = {"P100": "#0072B2", "P300": "#56B4E9", "Lorenz": "#CC79A7", "OU10": "#009E73", "OU40": "#E69F00"}
MRK = {"P100": "o", "P300": "s", "Lorenz": "^", "OU10": "D", "OU40": "v"}


# ── detection-limit model ──────────────────────────────────────────────────────
def detection_mask(y, severity, rng):
    """Boolean keep-mask: each point kept with prob sigma((y_lim - y)/s), y_lim the `severity`
    percentile of y, s = SOFT * sd(y). Larger y (fainter) is preferentially dropped."""
    y = np.asarray(y, float)
    sd = y.std()
    if sd == 0:
        return np.ones(len(y), bool)
    z = (y - np.percentile(y, severity)) / (SOFT * sd)
    p_keep = 1.0 / (1.0 + np.exp(np.clip(z, -30, 30)))
    return rng.random(len(y)) < p_keep


# ── fixed-scale targets H*(Delta, m) ───────────────────────────────────────────
def regular_truth(gen, seed, n_ref=N_REF, nrep=NREP_TRUTH):
    """Mean PE over nrep long regular series at step Delta (days), for periodic/OU."""
    acc = {(d, m): [] for d in DELTAS for m in MS}
    for r in range(nrep):
        rng = np.random.default_rng([seed, r, 7])
        for d in DELTAS:
            x = gen(np.arange(n_ref) * float(d), rng)
            for m in MS:
                acc[(d, m)].append(twpe.permutation_entropy(x, m)[0])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def lorenz_truth(rng, n_keep=N_KEEP_L):
    """H*_Lorenz(Delta, m) from one day-indexed trajectory sampled at stride Delta, plus the
    curve on a dense lag grid for panel (b)."""
    n_days = n_keep * max(DELTAS)
    x = P.lorenz_x(KAPPA * np.arange(n_days, dtype=float), rng=rng)
    tru = {(d, m): twpe.permutation_entropy(x[::d], m)[0] for d in DELTAS for m in MS}
    lags = np.unique(np.round(np.geomspace(4, 60, 24)).astype(int))
    curve = {m: np.array([twpe.permutation_entropy(x[::int(g)], m)[0] for g in lags]) for m in MS}
    return tru, lags, curve


def exact_ou_m3(delta, tau_c):
    r = np.exp(-float(delta) / tau_c)
    return float(twpe.shannon(P.gaussian_pattern_probs_m3(r, r * r)))


# ── per-star measurement ───────────────────────────────────────────────────────
def _grid(x, t, m, d, rng):
    try:
        H, Hc, K, _ = twpe.grid_pe_corrected(x, t, m, delta=float(d), eps=EPS_FRAC * d,
                                             n_offsets=N_OFF, n_cal=N_CAL, rng=rng)
        return H, Hc, K
    except ValueError:
        return np.nan, np.nan, 0


def _K(x, t, m, d):
    try:
        return twpe.grid_pe(x, t, m, delta=float(d), eps=EPS_FRAC * d, n_offsets=N_OFF)[2]
    except ValueError:
        return 0


def one_star(args):
    k, sid, typ, t0, nrep = args
    t = np.asarray(t0, float) - t0[0]
    base0 = dict(star=sid, type=typ)
    rows = []
    for sig, (gen, kind) in SIGNALS.items():
        for rep in range(nrep):
            rng = np.random.default_rng([2026, k, SIG_ID[sig], rep])
            x = gen(t, rng)
            # full mode
            for m in MS:
                for d in DELTAS:
                    H, Hc, K = _grid(x, t, m, d, rng)
                    rows.append(dict(base0, signal=sig, kind=kind, mode="full", severity=0,
                                     m=m, delta=d, rep=rep, H=H, Hc=Hc, K=K, frac_pts=1.0, scan=False))
            # detlim baseline
            mask = detection_mask(x, SEV0, rng)
            td, xd, fp = t[mask], x[mask], float(mask.mean())
            for m in MS:
                for d in DELTAS:
                    H, Hc, K = _grid(xd, td, m, d, rng)
                    rows.append(dict(base0, signal=sig, kind=kind, mode="detlim", severity=SEV0,
                                     m=m, delta=d, rep=rep, H=H, Hc=Hc, K=K, frac_pts=fp, scan=False))
        # severity scan (retention only), one rep, m = 3
        if sig in SCAN_SIGNALS:
            rng = np.random.default_rng([2027, k, SIG_ID[sig]])
            x = gen(t, rng)
            for sev in SEV_SCAN:
                mask = detection_mask(x, sev, rng)
                td, xd, fp = t[mask], x[mask], float(mask.mean())
                for d in DELTAS:
                    rows.append(dict(base0, signal=sig, kind=kind, mode="detlim", severity=sev,
                                     m=3, delta=d, rep=-1, H=np.nan, Hc=np.nan,
                                     K=_K(xd, td, 3, d), frac_pts=fp, scan=True))
    return rows


# ── driver ─────────────────────────────────────────────────────────────────────
def build_truth(proto=False):
    n_ref, nrep_t, n_keep = (40_000, 2, 3_000) if proto else (N_REF, NREP_TRUTH, N_KEEP_L)
    tru = {}
    for sig, (gen, kind) in SIGNALS.items():
        if kind in ("periodic", "ou"):
            for (d, m), v in regular_truth(gen, 101 + SIG_ID[sig], n_ref, nrep_t).items():
                tru[(sig, d, m)] = v
    lor, lags, curve = lorenz_truth(np.random.default_rng(777), n_keep)
    for (d, m), v in lor.items():
        tru[("Lorenz", d, m)] = v
    print("  H*_Lorenz(Delta) m=3:", {int(d): round(tru[("Lorenz", d, 3)], 3) for d in DELTAS})
    print("  H*_Lorenz(Delta) m=4:", {int(d): round(tru[("Lorenz", d, 4)], 3) for d in DELTAS})
    return tru, lags, curve


def compute(nrep, proto):
    stars = ogle.load_sample()
    if proto:
        stars = stars[:10] + stars[50:55] + stars[100:105]   # some of each class
    tru, lags, curve = build_truth(proto)
    tasks = [(k, s["id"], s["type"], s["t"], nrep) for k, s in enumerate(stars)]
    with Pool() as pool:
        rows = [r for chunk in pool.imap_unordered(one_star, tasks) for r in chunk]
    df = pd.DataFrame(rows)
    df["H_true"] = [tru.get((s, d, m), np.nan) for s, d, m in zip(df.signal, df.delta, df.m)]
    df["err"] = df.H - df.H_true
    df["errc"] = df.Hc - df.H_true
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    np.savez(OUT.with_suffix(".truth.npz"), lags=lags,
             **{f"curve_m{m}": curve[m] for m in MS})
    return df, lags, curve


def summarize(df):
    m = df[~df.scan & (df["mode"].isin(["full", "detlim"]))]
    g = m.groupby(["signal", "kind", "mode", "m", "delta"]).agg(
        bias=("err", "mean"), biasc=("errc", "mean"), sd=("errc", "std"), n=("errc", "count"),
        K=("K", "median"), nan=("Hc", lambda h: h.isna().sum()), H_true=("H_true", "first")).reset_index()
    g["se"] = g.sd / np.sqrt(g.n.clip(lower=1))
    return g


def plot(df, lags, curve):
    import matplotlib.pyplot as plt
    style.use()
    s = summarize(df)
    show = ["P100", "P300", "Lorenz", "OU10"]

    fig, axes = plt.subplots(2, 2, figsize=(style.DOUBLE, 5.0), constrained_layout=True)
    (axa3, axa4), (axb, axc) = axes

    # (a,b) corrected error vs Delta, full (solid) vs detlim (dashed), one panel per m
    for ax, m, lab in ((axa3, 3, "a"), (axa4, 4, "b")):
        ax.axhline(0, color=style.MUTED, lw=0.6)
        for sig in show:
            for mode, ls, mf in (("full", "-", True), ("detlim", "--", False)):
                q = s[(s.signal == sig) & (s["mode"] == mode) & (s.m == m)].sort_values("delta")
                q = q[~((q.signal == "P100") & (q.delta == 50))]  # Delta=P/2 Nyquist, see panel c
                if q.empty:
                    continue
                ax.errorbar(q.delta, q.biasc * 1e3, yerr=q.se * 1e3, color=COL[sig], marker=MRK[sig],
                            ls=ls, ms=3.2, lw=1.0, capsize=1.3, mfc=COL[sig] if mf else "white")
        ax.set_xscale("log"); ax.set_xticks(DELTAS); ax.set_xticklabels([str(d) for d in DELTAS])
        ax.minorticks_off()
        ax.set_title(f"corrected grid PE, $m={m}$", loc="left", fontsize=8.5)
        ax.set_xlabel(r"target scale $\Delta$ (d)")
        ax.set_ylabel(r"$\langle H_c\rangle - H^*(\Delta)$  ($\times10^{-3}$)")
        style.panel_label(ax, lab)
    h = [plt.Line2D([], [], color=COL[s_], marker=MRK[s_], ls="-", ms=3.5) for s_ in show]
    h += [plt.Line2D([], [], color=style.MUTED, ls="-"),
          plt.Line2D([], [], color=style.MUTED, ls="--")]
    axa3.set_ylim(top=axa3.get_ylim()[1] + 0.45 * (axa3.get_ylim()[1] - axa3.get_ylim()[0]))
    axa3.legend(h, show + ["full (signal-indep.)", "detlim (signal-dep.)"], fontsize=7.5, ncol=2, loc="upper center")

    # (c) fixed-scale targets H*(Delta)
    for sig in show:
        q = s[(s.signal == sig) & (s["mode"] == "full") & (s.m == 3)].sort_values("delta")
        axb.plot(q.delta, q.H_true, color=COL[sig], marker=MRK[sig], ms=3.2, lw=1.0, label=sig)
    axb.plot(lags, curve[3], color=COL["Lorenz"], lw=0.8, ls=":", alpha=0.7)
    axb.set_xscale("log"); axb.set_xticks(DELTAS); axb.set_xticklabels([str(d) for d in DELTAS])
    axb.minorticks_off()
    axb.set_xlabel(r"target scale $\Delta$ (d)")
    axb.set_ylabel(r"$H^*(\Delta)$  ($m=3$)")
    axb.set_title("fixed-scale target", loc="left", fontsize=8.5)
    axb.legend(fontsize=7.5, loc="best")
    style.panel_label(axb, "c")

    # (d) complete-window retention vs Delta under detlim severities (Lorenz, m=3)
    sc = df[df.scan & (df.signal == "Lorenz") & (df.m == 3)]
    full = df[(~df.scan) & (df["mode"] == "full") & (df.signal == "Lorenz") & (df.m == 3)]
    kfull = full.groupby("delta").K.median()
    for sev, a in zip(SEV_SCAN, np.linspace(0.4, 1.0, len(SEV_SCAN))):
        q = sc[sc.severity == sev].groupby("delta").agg(K=("K", "median"), fp=("frac_pts", "mean"))
        ret = (q.K / kfull.reindex(q.index)).to_numpy()
        axc.plot(q.index, ret * 100, color=style.INK, alpha=a, marker="o", ms=3.2, lw=1.0,
                 label=f"sev {sev}  (keep {q.fp.mean()*100:.0f}% pts)")
    axc.set_xscale("log"); axc.set_xticks(DELTAS); axc.set_xticklabels([str(d) for d in DELTAS])
    axc.minorticks_off(); axc.set_ylim(0, None)
    axc.set_xlabel(r"target scale $\Delta$ (d)")
    axc.set_ylabel("complete windows kept (% of full)")
    axc.set_title("Lorenz, detlim retention", loc="left", fontsize=8.5)
    axc.legend(fontsize=7.5, loc="best")
    style.panel_label(axc, "d")

    style.save(fig, "figS6_grid_validation", ROOT / "figs")

    pd.set_option("display.width", 220)
    t = s.copy(); t[["bias", "biasc", "sd"]] *= 1e3
    print(t.round({"bias": 1, "biasc": 1, "sd": 1, "K": 0, "H_true": 3}).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nrep", type=int, default=5)
    ap.add_argument("--proto", action="store_true", help="20-star smoke run")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if a.plot_only:
        d = np.load(OUT.with_suffix(".truth.npz"))
        plot(pd.read_csv(OUT), d["lags"], {m: d[f"curve_m{m}"] for m in MS})
    else:
        plot(*compute(a.nrep, a.proto))


if __name__ == "__main__":
    main()
