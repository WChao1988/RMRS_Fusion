"""Spatial filters with edge behaviour appropriate for bathymetry.

Ocean2's GaussianLongwave pads with zeros, which is harmless for a gravity
anomaly (mean ~0) but drags a bathymetric field (mean ~-5000 m) toward zero
within several sigma of the margin. Reflection padding removes that artifact.
"""

import numpy as np
from scipy.ndimage import gaussian_filter


def gaussian_lowpass(field, sigma):
    return gaussian_filter(field, sigma=sigma, mode="reflect")


def gaussian_highpass(field, sigma):
    return field - gaussian_lowpass(field, sigma)


def interior_mask(shape, margin_fraction=0.10):
    """Exclude the FFT wrap-around margin before computing error statistics."""
    nrow, ncol = shape
    r = int(round(nrow * margin_fraction))
    c = int(round(ncol * margin_fraction))
    mask = np.zeros(shape, dtype=bool)
    mask[r:nrow - r, c:ncol - c] = True
    return mask