"""Parker-Oldenburg density-interface inversion.

The iteration follows the variable-density formulation of Parker (1973) and
Oldenburg (1974) as implemented in Ocean2's ``methods.vparker``, with two
deliberate differences that make the baseline a gravity-only prediction:

* the reference depth is taken from the altimetry-derived background product
  rather than from the ship soundings;
* the long-wavelength background is the low-passed background product, so no
  ship sounding enters the baseline at any stage.

Units: gravity in mGal, density contrast in g/cm^3, depth in km, wavenumber in
rad/km, whence G = 6.67.
"""

from math import factorial

import numpy as np
from scipy.fftpack import fft2, ifft2
from scipy.signal.windows import tukey

from .filters import gaussian_highpass, gaussian_lowpass, interior_mask

G = 6.67


def wavenumber_magnitude(shape, longrkm, longckm):
    nrow, ncol = shape
    ky = (np.fft.fftfreq(nrow) * nrow / longrkm)[:, None]
    kx = (np.fft.fftfreq(ncol) * ncol / longckm)[None, :]
    return 2 * np.pi * np.sqrt(ky ** 2 + kx ** 2)


def tukey_taper(matrix, edge=0.02):
    """Suppress the FFT wrap-around discontinuity at the domain margins."""
    row = tukey(matrix.shape[0], edge)
    col = tukey(matrix.shape[1], edge)
    return matrix * np.outer(row, col)


def wiener_lowpass(frequency, reference_depth, noise_const):
    """Smith-Sandwell style trade-off between continuation and noise growth."""
    noise = noise_const * (frequency / (2 * np.pi)) ** 4 * np.exp(2 * frequency * reference_depth)
    return 1.0 / (1.0 + noise)


class ParkerOldenburg:
    def __init__(self, delta_rho, noise_const, long_width, mu=0.0, ga_width=60, order=5):
        self.delta_rho = delta_rho
        self.noise_const = noise_const
        self.long_width = long_width
        self.mu = mu
        self.ga_width = ga_width
        self.order = order
        self.reference_depth = None
        self.long_topography = None
        self.short_topography = None

    def fit(self, ga_grid, background, longrkm, longckm, ga_short=None):
        if ga_short is None:
            ga_short = gaussian_highpass(ga_grid, self.ga_width)
        frequency = wavenumber_magnitude(ga_grid.shape, longrkm, longckm)
        self.reference_depth = float(np.abs(background).mean()) * 1e-3
        lowpass = wiener_lowpass(frequency, self.reference_depth, self.noise_const)

        spectrum = fft2(tukey_taper(ga_short))
        continued = spectrum * np.exp(self.reference_depth * frequency) / (2 * np.pi * G * self.delta_rho)
        continued[0, 0] = 0j
        topo = ifft2(continued * lowpass).real
        for n in range(2, self.order + 1):
            nonlinear = np.zeros_like(continued)
            for j in range(2, n + 1):
                coef = (frequency - self.mu) ** (j - 1) / factorial(j)
                nonlinear += coef * fft2(topo ** j)
            residual_spectrum = continued - nonlinear
            residual_spectrum[0, 0] = 0j
            topo = ifft2(residual_spectrum * lowpass).real

        self.short_topography = topo - gaussian_lowpass(topo, self.long_width)
        self.long_topography = gaussian_lowpass(background, self.long_width)
        return self

    def predict_matrix(self):
        return self.long_topography + self.short_topography * 1e3

    def predict(self, mask):
        return self.predict_matrix()[mask]


def _score_one(params, ga_grid, background, longrkm, longckm, ga_short, mask_val, truth_val):
    delta_rho, noise_const, long_width, mu, ga_width, order = params
    model = ParkerOldenburg(delta_rho, noise_const, long_width, mu, ga_width, order)
    model.fit(ga_grid, background, longrkm, longckm, ga_short)
    pred = model.predict_matrix()[mask_val]
    return float(np.sqrt(np.mean((pred - truth_val) ** 2)))


class ParkerOldenburgSearch:
    """Grid search over the inversion parameters, scored on held-out validation."""

    def __init__(self, delta_rho_values, noise_const_values, long_width_values,
                 mu=0.0, ga_width=60, order=5, n_jobs=1):
        self.delta_rho_values = tuple(delta_rho_values)
        self.noise_const_values = tuple(noise_const_values)
        self.long_width_values = tuple(long_width_values)
        self.mu = mu
        self.ga_width = ga_width
        self.order = order
        self.n_jobs = n_jobs
        self.model = None
        self.search = None

    def fit(self, ga_grid, background, ship_val, longrkm, longckm, margin=0.10):
        mask_val = (ship_val != 0) & interior_mask(ship_val.shape, margin)
        truth_val = ship_val[mask_val]
        ga_short = gaussian_highpass(ga_grid, self.ga_width)

        combos = [(dr, nc, lw, self.mu, self.ga_width, self.order)
                  for dr in self.delta_rho_values
                  for nc in self.noise_const_values
                  for lw in self.long_width_values]
        args = [(p, ga_grid, background, longrkm, longckm, ga_short, mask_val, truth_val)
                for p in combos]

        if self.n_jobs > 1:
            from multiprocessing import Pool
            with Pool(self.n_jobs) as pool:
                scores = pool.starmap(_score_one, args)
        else:
            scores = [_score_one(*a) for a in args]

        shape = (len(self.delta_rho_values), len(self.noise_const_values), len(self.long_width_values))
        rmse_matrix = np.asarray(scores).reshape(shape)
        i, j, k = np.unravel_index(np.argmin(rmse_matrix), shape)
        self.search = {
            "delta_rho_values": list(self.delta_rho_values),
            "noise_const_values": list(self.noise_const_values),
            "long_width_values": list(self.long_width_values),
            "rmse_matrix": rmse_matrix.tolist(),
            "best_delta_rho": self.delta_rho_values[i],
            "best_noise_const": self.noise_const_values[j],
            "best_long_width": self.long_width_values[k],
            "best_val_rmse": float(rmse_matrix[i, j, k]),
        }
        self.model = ParkerOldenburg(self.delta_rho_values[i], self.noise_const_values[j],
                                     self.long_width_values[k], self.mu, self.ga_width, self.order)
        self.model.fit(ga_grid, background, longrkm, longckm, ga_short)
        return self.search

    def predict_matrix(self):
        return self.model.predict_matrix()