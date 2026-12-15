# Grid PE and TWPE — curated, vectorized re-implementation and re-analysis

Companion to the v1 notebook `../twpe_analysis.ipynb` in the repository root (left untouched).
v2 is a small package (`twpe/`) plus scripted experiments that regenerate every number
(`results/`) and figure (`figs/`). Everything runs with `./run_all.sh` (00–04 take about 2 min on 8 cores, 05–07 several
minutes each, and 08, the validation on the real cadences, a few hours on one core).

```
twpe/core.py        estimators: ordinal codes, PE, TWPE, grid PE (+ finite-sample correction), C_JS, D_KL, permutation null, C-H bounds
twpe/processes.py   continuous-time test processes (OU, sinusoid+OU, Lorenz), samplers, exact m=3 Gaussian patterns
twpe/surrogates.py  OU + photometric-noise fit (Kalman likelihood, irregular times) and red-noise surrogates
twpe/ogle.py        OGLE-III loader (same 150-star sample as v1; data read from ../data, the repository root)
twpe/style.py       figure style (journal sizes, Okabe-Ito, CVD-checked)
tests/run_tests.py  25 checks, incl. exact regression against v1 on all 150 stars
scripts/00..08      experiments; each writes results/*.csv and figs/*; --plot-only re-plots
```

## 1. What changed and why

| # | v1 issue | v2 |
|---|---|---|
| 1 | Synthetic tests generate values on an index grid and attach random timestamps afterwards, so the cadence never touches the values; E[p_w] = p by construction and the "bias < 0.2%" result is a property of the design | Processes live in continuous time and are **observed at** the timestamps (exact OU, sinusoid + OU, Lorenz via DOP853 dense output). Target: PE of the same process sampled uniformly at the same mean rate (`01_cadence_bias.py`) |
| 2 | Jitter `|N(1,σ)|+0.001` caps CV(Δt) at 0.66 (axis labelled σ); OGLE has CV 2.2–4 | Gamma intervals with exact CV, scanned 0–3; plus injection into the **real OGLE cadences** (`02_ogle_injection.py`) |
| 3 | Weight = first interval `t[i+1]-t[i]` only; τ>1 ignored | `interval="span"` (`t[i+(m-1)τ]-t[i]`) by default; `"first"` kept for comparison; `max_gap=` removes windows straddling a gap |
| 4 | D_KL compared raw across classes; its weight-noise floor CV_w²(S−1)/2K (S occupied patterns, K windows) is not removed | Per-star **weight-permutation null** (`weight_permutation_null`): z-score and p-value; the floor is in `dkl_noise_floor` and is verified in the tests |
| 5 | Ties broken by non-stable `argsort`, not reported (OGLE magnitudes have 3 decimals) | Explicit rule (order of appearance = `argsort(kind="stable")`), tie fraction always reported, `ties="drop"` option |
| 6 | w2 = 1/Δt explodes on nightly pairs (Δt down to 0.0025 d vs ⟨Δt⟩ ≈ 6 d) | Kept, but evaluated on the window span and shown to be unstable (Fig. S1) |
| 7 | `warnings.filterwarnings('ignore')` hides N < 5·m!; m = 5, 6 used with K ≈ 500 | No global warning filter; finite-sample regime marked in Fig. 5 and K/m! stored |
| 8 | `except: pass` silently drops stars | Errors propagate; stars with < 50 points are skipped with a message |
| 9 | Python loop over windows, dict histograms | Lehmer-coded patterns + `bincount`: 100–180× faster, 10⁷ points (m = 6) in 0.2 s (Fig. S3) |
| 10 | Minor: tautological sympy "proof" and σ = 0 "Monte Carlo" repeating one deterministic number; Lorenz by Euler with no transient; AR(1) from x₀ = 0; label `D_KL[p‖p_w]` for a symmetric quantity; unused `C_std_v`; unpinned requirements; dual-axis Fig. 1 | Uniform limit checked as an exact test for every weight and interval; RK (DOP853) with 50-unit transient; stationary OU start; label "symmetrized"; dead code removed; `requirements.txt` pinned; no dual axes |

With `interval="first"` v2 reproduces v1 to 2×10⁻¹⁵ on all 150 stars (H_p, H_TWPE, C, D_KL),
so every difference below comes from the method choices above, not from a re-implementation.

## 2. Results, v1 vs v2

**Synthetic, physically sampled (Fig. 1, S1; N = 2000, m = 4, 100 reps).** Error ⟨H⟩ − H_p^uniform ×10⁻³ at CV = 3:

| process | H_p (no correction) | TWPE w1 first (v1) | TWPE w1 span | TWPE w2 span |
|---|---|---|---|---|
| OU, τ_c = ⟨Δt⟩ | −53 | −91 | −43 | −564 |
| OU, τ_c = 10⟨Δt⟩ | −23 | −86 | −21 | −538 |
| sinusoid P = 25⟨Δt⟩ + OU | +64 | −9 | +63 | −440 |
| Lorenz x | −27 | +120 | +241 | −325 |

TWPE does not correct irregular sampling in general: the span version helps slightly for OU,
the first-interval version helps only for the sinusoid, both make Lorenz much worse, and w2 fails.

**D_KL (Fig. 2).** In the v1 design D_KL equals CV_w²(S−1)/2K for every process to within a few
percent (no free parameters) and z ≈ 0: the "stochastic > chaotic" ordering is the number of
occupied patterns (24 vs 14), not dynamics. Under physical sampling, z is large only for the smooth
Lorenz signal and ≲ 3 for the others.

**Injection with real OGLE cadences (Fig. 3).** Periodic signals give z ≈ 3–6 only for P ≲ 60 d;
at Mira-like periods (200–550 d) the median z is < 1. The red-noise control stays at z ≈ 0.

**OGLE-III, 150 stars (Fig. 4, S2; `results/ogle_stats.txt`).** z of D_KL (mean ± sd):

| class | v1 (first) | v2 (span) | span, ties dropped | span, gap windows dropped |
|---|---|---|---|---|
| Mira | 4.7 ± 3.2 | 7.7 ± 4.5 | 7.9 ± 4.7 | 8.3 ± 10.3 |
| SRV | 2.7 ± 1.7 | 3.9 ± 2.4 | 4.2 ± 2.7 | 5.5 ± 5.6 |
| OSARG | 0.5 ± 1.2 | 0.5 ± 1.2 | 0.7 ± 1.3 | 1.4 ± 2.4 |

* OSARG D_KL is at the weight-noise floor (only 10–14% of stars have permutation p < 0.05).
* Mira and SRV are above it (permutation p < 0.05 for 84% and 82% of stars with span; 82% and
  66% with v1), more strongly than the toy injection at Mira-like periods predicts.
* Mira > SRV (Holm p = 5×10⁻⁶ with span) **disappears when windows straddling the seasonal gap
  are removed** (p = 0.34); Mira/SRV > OSARG survives every configuration.
* The 4.6% of windows that straddle a gap > 60 d carry 38% of the w1 weight, under both interval
  definitions (Fig. S2b).
* Median tie fraction: Mira 5.7%, SRV 12.9%, OSARG 19.8% of windows (Fig. S2a).

**Sensitivity (Fig. 5).** At m = 5 and 6, K/m! ≈ 3.9 and 0.7: all estimators drop for every class
(finite-sample bias), so m ≥ 5 is not interpretable with these light curves. w1 and w2 agree poorly
(r = 0.45, 0.56, 0.08 for Mira, SRV, OSARG).

**A scale-fixed alternative: grid PE (Fig. 6, 7; `05_grid_pe.py`).** The target of an
irregularly sampled estimate is H\*(Δ), the PE of the process at a fixed scale Δ. `grid_pe` reads it
by putting a grid of step Δ over the time axis, giving each node the nearest observation within
ε = 0.25Δ (measured values, no interpolation), and using only windows of m consecutive filled
nodes. Against H\*(Δ) (long regular run; exact Gaussian formula for OU at m = 3):

* It **approaches the scale-fixed target** H\*(Δ): the error shrinks with N, while H_p and TWPE do not
  move (at fixed ε it converges to a mixture over [Δ−2ε, Δ+2ε], within a few ×10⁻³ of H\* at ε = 0.25Δ). OU at m = 3,
  CV = 3, Δ = ⟨Δt⟩: H_p = 0.972 for both N = 2000 and 20000, exact 0.995; grid PE 0.969 ± 0.018
  (N = 2000) and 0.993 ± 0.003 (N = 20000), and the remaining −2×10⁻³ is the finite-sample bias of
  ~770 windows.
* Error ×10⁻³ at CV = 3, N = 20000, Δ = 4⟨Δt⟩ (m = 4): OU fast −5.0, OU slow −5.1, sinusoid +1.3,
  Lorenz +5.3. At Δ = ⟨Δt⟩, H_p gives −54, −24, +65, −26 and TWPE span −39, −18, +69, +249.
* The price is data: with ε = 0.25Δ only 0.2–1% of the nodes start a complete window at CV = 3
  (2–14% at CV = 1). With N = 2000 at CV = 3 there are ~20–80 windows and the finite-sample bias
  dominates (−50 to −270 ×10⁻³). It needs long series, a coarser Δ, or a finite-sample correction.

**Grid PE on the 150 OGLE-III stars (Fig. 8; `06_ogle_grid.py`, `results/ogle_grid_stats.txt`).**
Δ = 2–50 d, ε = 0.25Δ, 8 grid offsets, m = 3 and 4. The null shuffles each star's magnitudes
among its observation times, so it fills the same nodes with the same K and has the same
finite-sample bias. K is pooled over offsets that reuse observations, so it is not a count of
independent windows; the null is built the same way, so the z-scores remain valid.

* The OGLE cadence is dense enough within seasons: median K ≈ 300–850 for Δ = 2–20 d (m = 3).
* m = 3, z > 2 against the null: Mira 90–100% of stars at every Δ; SRV 98–100% for Δ ≤ 13 d,
  falling to 68% at 50 d; OSARG 36–70%, highest at Δ = 3–5 d.
* H(Δ) has a minimum near Δ ≈ 5–8 d (Mira median 0.59, SRV 0.78, OSARG ≈ 0.97–0.99). It rises at
  small Δ, where photometric noise dominates, and at large Δ, where the window covers a sizeable
  fraction of the period.
* All three class pairs differ at every Δ (Holm p ≤ 3×10⁻⁴; Mira–SRV ≤ 4×10⁻⁷). These are
  windows that never cross a seasonal gap, unlike the TWPE Mira > SRV result, which disappeared
  once gap windows were removed.
* Against Δ/P₁ the stars share an envelope: H reaches ≈ 1 for Δ/P₁ ≳ 0.2–0.3, as expected when
  each window covers more than about half a cycle.

**Sensitivity of grid PE (Fig. 9–11; `07_grid_sensitivity.py`, `results/sensitivity_grid_stats.txt`).**

* *Timing tolerance (simulation, N = 20000, Δ = 2⟨Δt⟩).* With enough windows the bias accepted
  through jitter is small: |error| ≤ 8×10⁻³ for ε = 0.1–0.4Δ at CV = 1, and ≤ 15×10⁻³ for ε = 0.25–0.4Δ
  at CV = 3. The large errors at ε ≤ 0.1Δ and CV = 3 are finite-sample (K = 3–26 windows), not jitter.
  ε = 0.25Δ is a reasonable default; ε = 0.4Δ trades a little jitter for 2–4× more windows.
* *Grid offsets (simulation, N = 2000, CV = 3).* Pooling offsets lowers the sd 2–5× from 1 to 8
  offsets, with little gain beyond 8.
* *OGLE, one parameter at a time (Δ = 3, 8, 20 d).* The ranking of stars is stable (Spearman with the
  base configuration ≥ 0.95 for ε = 0.4Δ, 4 or 16 offsets, ties dropped, m = 4 and 5; 0.71–0.98
  with a single offset or ε = 0.1Δ, which keep far fewer windows). All three class pairs differ in
  every configuration (max Holm p ≤ 5×10⁻³; ≤ 2×10⁻⁵ excluding the single-offset case at 3 d).
  Dropping tied windows changes the class medians by ≤ 0.03.
* *Red-noise null.* OU + photometric noise fitted to each star (exact Kalman likelihood at the
  observed times), surrogates at the same times quantized to 0.001 mag. Calibration with synthetic
  OU stars on the 150 real cadences: P(z > 2) = 4.2% over all scales (1.3–7.3% per scale; nominal
  2.3%), so the test is slightly liberal. Data, stars with z > 2: Mira 88–100% for Δ ≤ 30 d (68% at
  50 d); SRV 82–100% for Δ ≤ 13 d, 70% at 20 d, then 34% and 8%; OSARG 38–66% for Δ ≤ 5 d but only
  8–20% for Δ ≥ 13 d, i.e. at long scales OSARGs are largely consistent with red noise.
* *Split halves.* H from the first and second half of each light curve: Spearman 0.86, 0.94, 0.92 at
  Δ = 3, 8, 20 d; every class pair still differs using one half only (p ≤ 1.2×10⁻⁶).
* *Photometric noise.* Adding the reported errors once more moves H by sd 0.002–0.021, small next to
  the between-star spread (IQR 0.09–0.16 for Mira and SRV), but raises H systematically at Δ = 3 d
  (+0.05 Mira, +0.08 SRV), still +0.016 Mira / +0.030 SRV at Δ = 8 d, and ≤ 0.002 by Δ = 20 d. Small
  scales are therefore partly set by the photometric noise; Δ ≳ 13 d is the safer range for interpretation.

**Finite-sample correction (`twpe.grid_pe_corrected`).** Windows overlap and grid offsets reuse
observations, so the textbook Miller–Madow term (S−1)/2K is too small. The effective sample size is
calibrated on the same nodes with shuffled magnitudes (true H = 1): K_eff = (m!−1)/(2b), b the mean
plug-in deficit in nats, and H_corr = H + (S_obs−1)/(2 K_eff ln m!).

* OU, m = 3, CV = 3, against the exact H\*(Δ): N = 2000, error −26 → −6 ×10⁻³ at Δ = ⟨Δt⟩ and
  −14 → −3 at Δ = 2.2⟨Δt⟩; N = 20000, |error| ≤ 1.3×10⁻³ after correction at every Δ.
* Four processes, m = 4, CV = 3: with N = 20000, |error| ≤ 9×10⁻³ after correction. It cannot
  rescue K < m!: N = 2000 at Δ = ⟨Δt⟩ (K ≈ 19 < 24) is still off by −85 to −153 ×10⁻³.
* OGLE: K_eff/K = 0.37–1.07; the correction adds a median +0.002 to +0.011 to H at m = 3 and
  +0.006 to +0.032 at m = 4. On split halves it removes the shortfall against the full curve
  (−3 to −7 → +1 to +4 ×10⁻³).
* The z-scores need no correction: every null is computed on the same nodes and has the same K.

**Red-noise threshold.** Taking the 97.7% quantile of the calibration z-scores gives z > 2.52 as
the threshold with the nominal 2.3% false-positive rate. With it the fractions of stars change by
≤ 0.08 (`sensitivity_grid_stats.txt`), so the conclusions above stand.

## 3. Recommended defaults for grid PE

| parameter | default | robustness check | reason |
|---|---|---|---|
| m | 3 | 4 | K/m! ≥ 35 at m = 3 for every Δ (≥ 50 for Δ ≤ 30 d); ≈ 6–35 at m = 4; 2–5 at m = 5 (finite-sample regime). Star ranking unchanged (Spearman ≥ 0.95) |
| ε | 0.25 Δ | 0.4 Δ | jitter bias ≤ 15×10⁻³ at CV = 3; ε = 0.1 Δ loses 80–90% of the windows |
| grid offsets | 8 | 4, 16 | sd stops decreasing beyond 8 |
| Δ (OGLE) | 8, 13, 20, 30, 50 d | 2–5 d, marked as noise-affected | photometric noise raises H by 0.05–0.08 at 3 d and ~0.03 (SRV) at 8 d, ≤ 0.002 by 20 d, so Δ ≳ 13 d is the noise-free range; above 50 d the window (2Δ) approaches a season and K drops |
| ties | kept (order of appearance), fraction reported | tied windows dropped | medians move ≤ 0.03 |
| entropy reported | H_corr (finite-sample corrected) | raw H | absolute values comparable across stars and Δ |
| nulls | both: shuffle (white noise, same nodes) and red noise (OU + photometric noise) | — | report z > 2 for both and z > 2.52 for the red-noise null (calibrated 2.3% false-positive rate) |

General rule for other data sets: Δ_min ≈ 2–3× the median sampling interval within a season, and
large enough that the photometric noise does not set H (check by perturbing with the errors);
Δ_max such that (m−1)Δ ≤ half a typical season and K_eff ≥ 10 m!. For physical comparisons also
report Δ/P.

## 4. Open decisions for the paper

0. **Strategy.** The paper is rebuilt around grid PE (target H\*(Δ)), with TWPE as the
   motivating negative result. Decided: both nulls, finite-sample correction, defaults above.
1. **Weight definition.** Window span is the natural choice and the v2 default, but neither
   definition corrects irregular sampling in general (Fig. 1).
2. **Gaps.** Report results with and without gap-straddling windows; the Mira–SRV separation
   depends on them.
3. **D_KL.** Report z (or p) against the permutation null, not raw D_KL.
4. **w2.** Drop it, or regularize it (e.g. floor Δt at a fraction of ⟨Δt⟩).

## 5. Validation on the real cadences (`08_grid_validation_cadence.py`, Fig. S5 of the paper)

Each of the 150 OGLE cadences lends its timestamps to a known signal (Lorenz x, OU with τ_c = 10 and 40 d,
sinusoid + OU with P = 100 and 300 d); grid PE (ε = 0.25Δ, 8 offsets, Δ = 8–50 d, m = 3 and 4, 5 noise
realisations per star) is compared with H\*(Δ) from a regular series of the same signal. Mean corrected error
(×10⁻³, m = 3, signal-independent sampling): Lorenz −2 to −9 (largest at Δ = 50 d); OU and P = 300 d −1 to −4.4
for Δ ≤ 30 d; m = 4 Lorenz at Δ = 50 d about −30 (median K ≈ 150). With a soft detection limit the error is
−0.01 to −0.03 at m = 3 and about −0.10 for Lorenz at m = 4, Δ = 50 d.

Reproducibility notes:
* Seeds are fixed (an earlier version seeded with Python's `hash()` of a string, which changes between runs; the
  script now uses a fixed index per signal), and the shuffle calibration uses 20 shuffles (`N_CAL = 20`).
* The Lorenz trajectory (DOP853, `rtol = atol = 1e-9`) is chaotic, so results depend on the SciPy version; the
  pinned versions are in `requirements.txt`. A rerun with SciPy 1.13.1 / NumPy 1.26.4 agrees with the shipped CSV to a median
  of 0.7×10⁻³ in the aggregates, but differs more for the Lorenz and P = 100 d signals.
* For P = 100 d at Δ = P/2 = 50 d (Nyquist) the sign of the error depends on the realisation of the reference series
  (H\* there is 0.83 in one run and 0.91 in another): do not interpret that point.
* Runtime: a few hours on one core.

## Figure numbers in the paper

Figure references in sections 1–4 above and the list under "Figures" below use the script numbering; the paper numbers its figures differently.

| file | paper | file | paper |
|---|---|---|---|
| `fig1_cadence_bias` | Fig. 1 | `figS1_cadence_bias_w2` | Fig. S1 |
| `fig2_dkl_null` | Fig. 2 | `fig3_ogle_injection` | Fig. S2 |
| `fig6_grid_pe` | Fig. 3 | `figS2_ogle_diagnostics` | Fig. S3 |
| `fig7_grid_pe_ou` | Fig. 4 | `fig5_sensitivity` | Fig. S4 |
| `fig9_grid_sensitivity_sim` | Fig. 5 | `figS6_grid_validation` | Fig. S5 |
| `fig4_ogle_application` | Fig. 6 | `figS3_benchmark` | Fig. S6 |
| `fig8_ogle_grid` | Fig. 7 | `fig11_rednoise_null` | Fig. 8 |
| `fig10_grid_sensitivity_ogle` | Fig. 9 | `fig7_grid_pe_tradeoff` | not in the paper |

## Figures

| file | content |
|---|---|
| `fig1_cadence_bias` | error of H_p and TWPE (w1, both intervals) vs CV, four processes |
| `fig2_dkl_null` | (a) v1 design: D_KL = noise floor; (b) z under physical sampling |
| `fig3_ogle_injection` | injection into the real OGLE cadences vs period |
| `fig4_ogle_application` | C–H plane, z by class (v1 vs span), z vs catalogue period |
| `fig5_sensitivity` | H vs m per class; w1 vs w2 |
| `fig6_grid_pe` | grid PE vs target scale Δ (N = 2000, 20000), H_p and TWPE for reference, CV = 3 |
| `fig7_grid_pe_ou` | grid PE against the exact OU curve H\*(Δ) (m = 3); fraction of windows kept |
| `fig8_ogle_grid` | grid PE of the OGLE stars: windows kept, H(Δ) per class with shuffle null, H vs Δ/P₁ |
| `fig9_grid_sensitivity_sim` | grid PE in simulation: error vs tolerance ε (CV = 1, 3), sd vs number of offsets |
| `fig10_grid_sensitivity_ogle` | OGLE: H(8 d) under each parameter change, split halves, photometric errors added |
| `fig11_rednoise_null` | red-noise null: calibration on synthetic OU, stars with z > 2 vs Δ (shuffle vs red noise) |
| `figS1_cadence_bias_w2` | Fig. 1 including w2 |
| `figS2_ogle_diagnostics` | ties, weight share of gap windows, raw D_KL vs floor |
| `figS3_benchmark` | v1 vs v2 runtime |
| `figS6_grid_validation` | grid PE on the real OGLE cadences against H\*(Δ) (script 08): error, K, detection limit, P = 100 d |
