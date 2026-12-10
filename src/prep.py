"""Normalisation for Affymetrix Average Difference data.

The raw table is *not* log-transformed and is not background-corrected: 30 % of
all values are negative (min -10,867), which is normal for Average Difference —
it is a difference of perfect-match and mismatch intensities, so noise around zero
comes out negative. Two consequences the code must respect:

* `log2(x)` is undefined for x <= 0, so clip at 1 first (`log2(max(x,1))`), which
  maps every non-positive value onto 0 bits. This is the usual convention and it
  keeps the ordering of positive values intact.
* Non-positive values carry no usable "expression" signal; after clipping they are
  all exactly 0, so a per-probe variance filter on the clipped data also removes
  most junk probes.
"""
from __future__ import annotations

import numpy as np


def log2_clip(X: np.ndarray, floor: float = 1.0) -> np.ndarray:
    if X.min() < 0:
        assert floor >= 1.0, "clip floor must be >= 1 so log2 stays finite"
    return np.log2(np.clip(X, floor, None))


def variance_filter(X: np.ndarray, min_sd: float = 0.1) -> np.ndarray:
    """Return a boolean mask of probes with enough variance to be informative."""
    return X.std(axis=0) > min_sd


def noise_probes(n_samples: int, n_probes: int, seed: int = 0) -> np.ndarray:
    """Standard-normal pseudo-probes with no relation to any label."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_probes))
