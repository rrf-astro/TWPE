# Permutation entropy at a fixed time scale for irregularly sampled series (TWPE and grid PE)

**Authors:** R. R. Ferreira, D. Sierra-Porta, A. M. S. Borin
**Paper:** *Permutation entropy at a fixed time scale for unevenly sampled time series, with an application to OGLE-III long-period variables* (in preparation, Phys. Rev. E)

## What is here
- `gridpe/` — **main package of the paper.** Grid PE (a fixed-scale PE estimator for irregular series), a finite-sample correction, a shuffle null and an OU + photometric-noise red-noise null, with unit tests and scripts that regenerate every number and figure (`gridpe/run_all.sh`). See `gridpe/README.md`.
- `twpe_analysis.ipynb`, `data/`, `figs/`, `supplementary/` — the original analysis of time-weighted permutation entropy (TWPE) on synthetic series and 150 OGLE-III long-period variables. In the paper this is the starting point and a negative result: re-weighting the windows of an irregular series cannot recover the pattern distribution at a single time scale, and the TWPE class differences on OGLE depend on windows that straddle the seasonal gaps. The notebook is kept unchanged for reproducibility.

## Quick start
```
pip install -r gridpe/requirements.txt
python gridpe/tests/run_tests.py
```
The OGLE light curves are read from `data/observed/ogle3_lpv`; missing ones are downloaded from the OGLE FTP server and cached.

## License
MIT (see `LICENSE`).
