"""Observation constraints: ship soundings, auto shallow peaks, water/land mask.

No bathymetry product is used; the long-wave background comes from soundings only.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter, uniform_filter

from .utils import GaussianLongwave


def coast_distance(water):
    """Distance in cells from each water cell to the nearest land cell."""
    return distance_transform_edt(water)


def auto_peaks(ship, window, prominence, max_depth):
    """Local shoal anchors extracted from the soundings themselves."""
    mask = ship != 0
    filled = np.where(mask, ship, 0.0)
    count = uniform_filter(mask.astype(float), size=window)
    mean = uniform_filter(filled, size=window) / np.maximum(count, 1e-9)
    local_max = maximum_filter(np.where(mask, ship, -1e9), size=window)
    peak = (mask & (ship == local_max) & (ship > mean + prominence)
            & (ship > max_depth))
    return np.where(peak, ship, 0.0), int(peak.sum())


def ship_background(ship, sigma):
    """Long-wave topography interpolated from soundings only, no product."""
    return GaussianLongwave(sigma).fit_transform_sparse_safety(ship)


def ship_background_block(ship, block):
    """Block-mean plus bicubic background (tested alternative, break-preserving)."""
    import cv2
    from scipy.ndimage import distance_transform_edt
    nrow, ncol = ship.shape
    br, bc = nrow // block, ncol // block
    mask = ship != 0
    sums = ship[:br * block, :bc * block].reshape(br, block, bc, block).sum(axis=(1, 3))
    cnts = mask[:br * block, :bc * block].reshape(br, block, bc, block).sum(axis=(1, 3))
    means = np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan)
    if np.isnan(means).any():
        idx = distance_transform_edt(np.isnan(means), return_distances=False,
                                     return_indices=True)
        means = means[tuple(idx)]
    coarse = np.nan_to_num(means, nan=0.0)
    return cv2.resize(coarse.astype(np.float32), (ncol, nrow),
                      interpolation=cv2.INTER_CUBIC).astype(float)


def ship_background_linear(ship, sigma):
    """Piecewise linear interpolation with Gaussian smoothing for the background (tested alternative)."""
    from .linear_longwave import LinearLongwave
    return LinearLongwave(sigma).fit_transform_sparse_safety(ship)