"""Spatial utilities adapted from Ocean2 ``utils.earthspace`` (subset used here)."""

import math

import numpy as np
import torch
from scipy import fft
from sklearn.model_selection import train_test_split
from torch import nn

from .gaussian_longwave import GaussianLongwave  # noqa: F401  (re-export)


def geocentric_radius(lat_deg):
    a = 6378137.0
    f = 1.0 / 298.257223563
    b = a * (1 - f)
    phi = math.radians(lat_deg)
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)
    num = math.sqrt((a * a * cos_phi) ** 2 + (b * b * sin_phi) ** 2)
    den = math.sqrt((a * cos_phi) ** 2 + (b * sin_phi) ** 2)
    return num / den * 1e-3


def points_distance(point1, point2):
    lat1, lon1 = point1
    lat2, lon2 = point2
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    return c * geocentric_radius((lat1 + lat2) / 2)


def tri(topography, kernel_size=5):
    grid = torch.from_numpy(topography).float().unsqueeze(0)
    kernel = nn.Conv2d(1, 1, kernel_size, padding=kernel_size // 2,
                       padding_mode="reflect", bias=False)
    kernel.weight.data = torch.ones_like(kernel.weight)
    kernel.requires_grad_(False)
    second = 2 * kernel(grid) * grid
    first = kernel(grid ** 2)
    third = kernel_size ** 2 * grid ** 2
    out = torch.sqrt(torch.clamp(first - second + third, min=0.0))
    return out.squeeze().data.numpy()


def split_ship_by_blocks(ship_grid, block_size=12, validation_size=0.2, random_state=42):
    nrow_block = ship_grid.shape[0] // block_size
    ncol_block = ship_grid.shape[1] // block_size
    train_index, test_index = train_test_split(
        np.arange(0, nrow_block * ncol_block), test_size=validation_size,
        random_state=random_state)
    mask_test = np.zeros_like(ship_grid, dtype=bool)
    for idx in test_index:
        r, c = idx // ncol_block, idx % ncol_block
        mask_test[r * block_size:r * block_size + block_size,
                  c * block_size:c * block_size + block_size] = True
    mask_ship = ship_grid != 0
    mask_test = mask_ship * mask_test
    mask_train = mask_ship * ~mask_test
    ship_train, ship_test = ship_grid.copy(), ship_grid.copy()
    ship_train[~mask_train] = 0.0
    ship_test[~mask_test] = 0.0
    return ship_train, ship_test


def compute_2d_psd(data, dx, dy):
    nx, ny = data.shape
    f = fft.fftshift(fft.fft2(data))
    psd = np.abs(f) ** 2 / (nx * ny)
    kx = fft.fftshift(fft.fftfreq(nx, dx))
    ky = fft.fftshift(fft.fftfreq(ny, dy))
    return psd, kx, ky


def radial_psd(data, dx, dy):
    nx, ny = data.shape
    psd, kx, ky = compute_2d_psd(data, dx, dy)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    k_mag = np.sqrt(kxx ** 2 + kyy ** 2)
    k_max = np.max(k_mag)
    k_min = 1 / (max(nx * dx, ny * dy))
    bins = np.logspace(np.log10(k_min), np.log10(k_max), 200)
    centres = (bins[:-1] + bins[1:]) / 2
    out = np.zeros(len(centres))
    counts = np.zeros(len(centres))
    for i in range(len(bins) - 1):
        m = (k_mag >= bins[i]) & (k_mag < bins[i + 1])
        counts[i] = np.sum(m)
        out[i] = np.mean(psd[m]) if counts[i] > 0 else np.nan
    wl = 1 / centres
    valid = (counts > 0) & (out > 0)
    return wl[valid], 10 * np.log10(out[valid])