#!/usr/bin/env bash
# Reproduce every result and figure of the grid PE package. Run from anywhere. Scripts 00-04 take ~2 min on 8 cores, 05-07 several minutes each,
# and 08 (validation on the real cadences) a few hours on one core.
set -euo pipefail
cd "$(dirname "$0")"
python3 tests/run_tests.py
python3 scripts/00_benchmark.py
python3 scripts/01_cadence_bias.py --nrep 100
python3 scripts/02_ogle_injection.py
python3 scripts/03_ogle_application.py --nperm 2000
python3 scripts/04_sensitivity.py
python3 scripts/05_grid_pe.py --nrep 100
python3 scripts/06_ogle_grid.py
python3 scripts/07_grid_sensitivity.py --nrep 50 --nnull 100
python3 scripts/08_grid_validation_cadence.py
