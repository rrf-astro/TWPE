"""Time-Weighted Permutation Entropy (TWPE), vectorized reference implementation (v2)."""
from .core import (KL_EPS, analyze, ch_bounds, code_to_pattern, complexity, dkl_noise_floor,
                   embed, grid_pe, grid_pe_corrected, js_disequilibrium, kl_sym, ordinal_codes,
                   pattern_probs, permutation_entropy, shannon, time_weights, twpe, weight_permutation_null,
                   window_intervals, window_max_gap)

__version__ = "2.0.0"
