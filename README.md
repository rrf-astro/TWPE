# Permutation entropy at a fixed time scale for irregularly sampled series (TWPE and grid PE)

**Authors:** R. R. Ferreira, D. Sierra-Porta, A. M. S. Borin
**Paper:** *Permutation entropy at a fixed time scale for unevenly sampled time series, with an application to OGLE-III long-period variables* (in preparation, Phys. Rev. E)

## What is here
- `gridpe/` — **main package of the paper.** Grid PE (a fixed-scale PE estimator for irregular series), a finite-sample correction, a shuffle null and an OU + photometric-noise red-noise null, with unit tests and scripts that regenerate every number and figure (`gridpe/run_all.sh`). See `gridpe/README.md`.
- `twpe_analysis.ipynb`, `data/`, `figs/`, `supplementary/` — the original analysis of time-weighted permutation entropy (TWPE) on synthetic series and 150 OGLE-III long-period variables. In the paper this is the starting point and a negative result: re-weighting the windows of an irregular series cannot recover the pattern distribution at a single time scale, and the TWPE class differences on OGLE depend on windows that straddle the seasonal gaps. The notebook is kept unchanged for reproducibility.

## Repository layout
```
gridpe/                  package of the paper: twpe/ (estimators), tests/, scripts/00-08, results/, figs/, run_all.sh
twpe_analysis.ipynb      original TWPE analysis (v1), unchanged
data/observed/ogle3_lpv  OGLE-III catalogue tables (light curves in phot_I/ are downloaded on first use and not tracked)
figs/, supplementary/    figures and supplementary scripts of the original TWPE analysis
```
`gridpe/` and the notebook share the same `data/` folder. The figure files of `gridpe/figs/` are numbered by script order; the table in `gridpe/README.md` gives the figure numbers used in the paper.

## Quick start
Grid PE package (Python 3.13; the exact versions used are pinned in `gridpe/requirements.txt`):
```
pip install -r gridpe/requirements.txt
python gridpe/tests/run_tests.py
```
The tests should end with `ALL PASSED` (25 checks). The OGLE light curves are read from `data/observed/ogle3_lpv/phot_I`; missing ones are downloaded from the OGLE FTP server on the first run (internet access needed) and cached.

To regenerate every result and figure: `cd gridpe && ./run_all.sh` (scripts 00-04 take a few minutes, 05-07 several minutes each, and 08, the validation on the real cadences, a few hours on one core). The Lorenz signal is chaotic, so its numbers depend on the SciPy version.

Original TWPE notebook: `pip install -r requirements.txt`, then open `twpe_analysis.ipynb` (the README of that analysis is kept as `README_TWPE_v1.md`).

## License
MIT (see `LICENSE`).
