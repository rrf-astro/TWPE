"""Experiment 2: injection-recovery with the real OGLE-III cadences.

Each of the 150 sample light curves lends its timestamps (seasonal gaps, nightly clusters,
CV ~ 2-4). Known signals are observed at those timestamps:

  periodic  : sinusoid of period P + OU red noise (tau_c = P/10, noise/amp = 0.3), an LPV toy
  aperiodic : OU with tau_c = P/10 only (same timescale, no periodicity), the control

for P from 20 to 1500 d. The target is the permutation entropy of the same process sampled
uniformly at the star's mean interval over the same number of points. This tells us what
the estimators and D_KL do when the period approaches the 1-yr observing season, which is
where Miras sit (median P1 ~ 330 d).

Outputs: results/ogle_injection.csv, figs/fig3_ogle_injection.
Usage: python3 scripts/02_ogle_injection.py [--plot-only]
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

M, NPERM = 4, 300
PERIODS = np.geomspace(20, 1500, 14)
OUT = ROOT / "results" / "ogle_injection.csv"
FAMILIES = {
    "periodic": lambda t, per, rng: P.harmonic_ou(t, per, amp=1.0, noise=0.3, rng=rng),
    "aperiodic": lambda t, per, rng: P.ou(t, per / 10, rng),
}


def one_star(args):
    k, sid, typ, t = args
    rng = np.random.default_rng([2026, k])
    t = t - t[0]
    tu = np.arange(len(t)) * np.mean(np.diff(t))
    rows = []
    for fam, gen in FAMILIES.items():
        for per in PERIODS:
            x = gen(t, per, rng)
            H_true = twpe.permutation_entropy(gen(tu, per, rng), M)[0]
            span = twpe.analyze(x, t, M, interval="span", n_perm=NPERM, rng=rng)
            first = twpe.analyze(x, t, M, interval="first", n_perm=NPERM, rng=rng)
            rows.append(dict(star=sid, type=typ, family=fam, P=per, H_true=H_true,
                             H_p=span["H_p"], H_first=first["H_tw"], H_span=span["H_tw"],
                             z_span=span["D_KL_z"], z_first=first["D_KL_z"],
                             DKL_span=span["D_KL"], DKL_first=first["D_KL"]))
    return rows


def compute():
    stars = ogle.load_sample()
    tasks = [(k, s["id"], s["type"], s["t"]) for k, s in enumerate(stars)]
    with Pool() as pool:
        rows = [r for chunk in pool.imap_unordered(one_star, tasks) for r in chunk]
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    return df


def plot(df):
    import matplotlib.pyplot as plt
    style.use()
    stars = ogle.load_sample()
    p1 = np.array([s["P1"] for s in stars if s["type"] == "Mira"])

    fig, axes = plt.subplots(1, 3, figsize=(style.DOUBLE, 2.45), constrained_layout=True)
    for d in ("H_p", "H_first", "H_span"):
        df["d_" + d] = df[d] - df.H_true
    g = df.groupby(["family", "P"])
    med = g.median(numeric_only=True).reset_index()
    q1 = g.quantile(0.25, numeric_only=True).reset_index()
    q3 = g.quantile(0.75, numeric_only=True).reset_index()

    def season(ax):
        ax.axvspan(np.percentile(p1, 10), np.percentile(p1, 90), color="#f2f2f2", lw=0, zorder=0)
        ax.axvline(365.25, color=style.MUTED, lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_xlim(PERIODS[0] / 1.15, PERIODS[-1] * 1.15)
        ax.set_xlabel("injected period / timescale $P$ (d)")

    for ax, fam, lab in ((axes[0], "periodic", "a"), (axes[1], "aperiodic", "b")):
        season(ax)
        ax.axhline(0, color=style.MUTED, lw=0.6)
        sel = med.family == fam
        for key, col in (("Hp", "d_H_p"), ("first", "d_H_first"), ("span", "d_H_span")):
            c, mk, ls, label = style.EST[key]
            ax.fill_between(med.P[sel], q1[col][sel], q3[col][sel], color=c, alpha=0.13, lw=0)
            ax.plot(med.P[sel], med[col][sel], color=c, marker=mk, ls=ls, ms=3, label=label)
        ax.set_title({"periodic": "sinusoid + red noise", "aperiodic": "red noise only (control)"}[fam],
                     loc="left", fontsize=7)
        style.panel_label(ax, lab)
    axes[0].set_ylabel(r"$H - H_p^{\rm uniform}$  (median, IQR)")
    axes[0].text(365.25 * 1.06, 0.97, "1 yr", transform=axes[0].get_xaxis_transform(),
                 fontsize=6, color=style.MUTED, va="top")
    axes[0].text(np.percentile(p1, 10) * 1.04, 0.03, "Mira $P_1$\n(10-90%)",
                 transform=axes[0].get_xaxis_transform(), fontsize=6, color=style.MUTED)
    ymin = min(a.get_ylim()[0] for a in axes[:2]); ymax = max(a.get_ylim()[1] for a in axes[:2])
    for a in axes[:2]:
        a.set_ylim(ymin, ymax)

    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3)

    ax = axes[2]
    season(ax)
    ax.axhspan(-2, 2, color="#e9e9e9", lw=0, zorder=0)
    for fam, ls in (("periodic", "-"), ("aperiodic", ":")):
        for key, col in (("first", "z_first"), ("span", "z_span")):
            c = style.EST[key][0]
            sel = med.family == fam
            ax.plot(med.P[sel], med[col][sel], color=c, ls=ls, marker=style.EST[key][1], ms=3,
                    mfc=c if fam == "periodic" else "white")
    ax.plot([], [], color=style.MUTED, ls="-", marker="o", ms=3, label="sinusoid + red noise")
    ax.plot([], [], color=style.MUTED, ls=":", marker="o", ms=3, mfc="white", label="red noise only")
    ax.set_yscale("symlog", linthresh=2, linscale=1.0)
    ax.set_yticks([-2, 0, 2, 5, 10, 20, 50])
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylabel(r"$z$ of $D_{\rm KL}$ (median)")
    ax.set_title(r"$D_{\rm KL}$ against the weight-permutation null", loc="left", fontsize=7)
    ax.legend(loc="upper right", fontsize=6)
    style.panel_label(ax, "c")
    style.save(fig, "fig3_ogle_injection", ROOT / "figs")

    pd.set_option("display.width", 200)
    print(med[["family", "P", "H_true", "d_H_p", "d_H_first", "d_H_span", "z_first", "z_span"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    plot(pd.read_csv(OUT) if a.plot_only else compute())
