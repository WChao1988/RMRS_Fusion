"""Fit one residual expert. The depth window in run.py blends the two experts."""

from math import factorial

import numpy as np
import torch
from scipy.fftpack import fft2, ifft2
from scipy.ndimage import distance_transform_edt, uniform_filter

from . import utils as es
from .constraints import (auto_peaks, ship_background, ship_background_block,
                          ship_background_linear)
from .correction import DEVICE, ResidualNet
from .filters import gaussian_highpass, interior_mask
from .inversion import G, tukey_taper, wavenumber_magnitude, wiener_lowpass

PREDICTORS = ("faa", "vgg", "east", "north", "prior", "tri", "coast", "bg",
              "water", "peakdist", "density")
REGIME_PREDICTORS = ("coast", "bg", "water", "peakdist", "density")
SLOPE_PREDICTORS = ("slopex", "slopey")


def gravity_shortwave(faa, water, background, gate_lo, gate_hi, longrkm, longckm,
                      delta_rho, noise_const, ga_width, order=5):
    """Oldenburg iteration with land excluded and shallow water gated off."""
    faa_w = np.where(water, faa, 0.0)
    short = gaussian_highpass(faa_w, ga_width)
    depth = np.abs(background)
    gate = np.clip((depth - gate_lo) / (gate_hi - gate_lo), 0.0, 1.0)
    short = short * gate
    freq = wavenumber_magnitude(faa.shape, longrkm, longckm)
    z0 = float(depth[water].mean()) * 1e-3
    lowpass = wiener_lowpass(freq, z0, noise_const)
    spec = fft2(tukey_taper(short))
    cont = spec * np.exp(z0 * freq) / (2 * np.pi * G * delta_rho)
    cont[0, 0] = 0j
    topo = ifft2(cont * lowpass).real
    for n in range(2, order + 1):
        nl = np.zeros_like(cont)
        for j in range(2, n + 1):
            nl += (freq ** (j - 1)) / factorial(j) * fft2(topo ** j)
        rs = cont - nl
        rs[0, 0] = 0j
        topo = ifft2(rs * lowpass).real
    return topo * 1e3


class Fusion:
    def __init__(self, gate_lo=100.0, gate_hi=400.0, delta_rho=1.5,
                 noise_const=9500.0, ga_width=60, bg_sigma=40,
                 peak_window=15, peak_prominence=30.0, peak_max_depth=-300.0,
                 coast_cells=2, peak_weight=3.0, coast_weight=2.0,
                 hidden=(64, 64, 64, 64, 64), seed=7, use_slopes=False,
                 prior_override=None, out_channel=16, use_regime=True,
                 transition_weight=1.0, bg_method="gauss", bg_block=30):
        self.gate_lo, self.gate_hi = gate_lo, gate_hi
        self.delta_rho, self.noise_const, self.ga_width = delta_rho, noise_const, ga_width
        self.bg_sigma = bg_sigma
        self.peak_window, self.peak_prominence = peak_window, peak_prominence
        self.peak_max_depth, self.coast_cells = peak_max_depth, coast_cells
        self.peak_weight, self.coast_weight = peak_weight, coast_weight
        self.hidden, self.seed = hidden, seed
        self.use_slopes = use_slopes
        self.prior_override = prior_override
        self.out_channel = out_channel
        self.use_regime = use_regime
        self.transition_weight = transition_weight
        self.bg_method, self.bg_block = bg_method, bg_block
        base = PREDICTORS if use_regime else tuple(p for p in PREDICTORS
                                                  if p not in REGIME_PREDICTORS)
        self.predictor_names = base + (SLOPE_PREDICTORS if use_slopes else ())
        self.d_g = None
        self.topography = None
        self.history = []
        self.best_epoch = None

    def _predictors(self, d, ship_fit, water, cdist, peaks, B):
        density = uniform_filter((ship_fit != 0).astype(float), size=self.peak_window)
        peakdist = distance_transform_edt(peaks == 0)
        channels = {
            "faa": d["faa"], "vgg": d["vgg"], "east": d["east"], "north": d["north"],
            "prior": d["prior"], "tri": es.tri(d["prior"], kernel_size=5),
            "coast": cdist, "bg": B, "water": water.astype(float),
            "peakdist": peakdist, "density": density}
        if self.use_slopes:
            slope_y, slope_x = np.gradient(d["prior"])
            slope_gate = np.clip((1500.0 - np.abs(B)) / 500.0, 0.0, 1.0)
            channels["slopex"] = slope_x * slope_gate
            channels["slopey"] = slope_y * slope_gate
        return np.stack([channels[n] for n in self.predictor_names], axis=0).astype(np.float32)

    def fit(self, d, ship_fit, ship_val, water, cdist, longrkm, longckm,
            nround=2000, lr=1e-3, eval_every=50, margin=0.10):
        if self.bg_method == "block":
            B = ship_background_block(ship_fit, self.bg_block)
        elif self.bg_method == "linear":
            B = ship_background_linear(ship_fit, self.bg_sigma)
        else:
            B = ship_background(ship_fit, self.bg_sigma)
        peaks, _ = auto_peaks(ship_fit, self.peak_window, self.peak_prominence,
                              self.peak_max_depth)
        H = gravity_shortwave(d["faa"], water, B, self.gate_lo, self.gate_hi,
                              longrkm, longckm, self.delta_rho, self.noise_const,
                              self.ga_width)
        d_g = np.where(water, B + H, 0.0)
        if self.prior_override is not None:
            d_g = np.where(water, self.prior_override, 0.0)
        self.d_g = d_g

        mask_ship = ship_fit != 0
        mask_peak = peaks != 0
        mask_coast = water & (cdist <= self.coast_cells) & ~mask_ship
        target = np.zeros_like(d_g)
        weight = np.zeros_like(d_g)
        target[mask_coast] = 0.0 - d_g[mask_coast]
        weight[mask_coast] = self.coast_weight
        target[mask_ship] = ship_fit[mask_ship] - d_g[mask_ship]
        weight[mask_ship] = 1.0
        band = mask_ship & (ship_fit > -1000) & (ship_fit < -200)
        weight[band] *= self.transition_weight
        target[mask_peak] = peaks[mask_peak] - d_g[mask_peak]
        weight[mask_peak] = self.peak_weight

        d["prior"] = d_g
        x = torch.from_numpy(self._predictors(d, ship_fit, water, cdist, peaks, B)).to(DEVICE)
        mean = x.mean(dim=(1, 2), keepdim=True)
        std = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        x = (x - mean) / std

        idx = torch.from_numpy(np.flatnonzero(weight > 0)).to(DEVICE)
        y_raw = target.reshape(-1)[np.flatnonzero(weight > 0)]
        w = weight.reshape(-1)[np.flatnonzero(weight > 0)]
        off, scale = float(y_raw.mean()), float(y_raw.std())
        y = torch.from_numpy(((y_raw - off) / scale).astype(np.float32)).to(DEVICE)
        wt = torch.from_numpy(w.astype(np.float32)).to(DEVICE)
        wt = wt / wt.mean()

        torch.manual_seed(self.seed)
        net = ResidualNet(len(self.predictor_names), self.out_channel, 3, self.hidden).to(DEVICE)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        best, best_state = np.inf, None
        mv = (ship_val != 0) & interior_mask(ship_val.shape, margin)
        truth_v = ship_val[mv]
        iv = torch.from_numpy(np.flatnonzero(mv)).to(DEVICE)
        for epoch in range(1, nround + 1):
            net.train()
            opt.zero_grad(set_to_none=True)
            pred = net(x).reshape(-1)[idx]
            loss = (wt * (pred - y) ** 2).mean()
            loss.backward()
            opt.step()
            if epoch % eval_every == 0 or epoch == nround:
                net.eval()
                with torch.no_grad():
                    fv = net(x).reshape(-1)[iv].cpu().numpy() * scale + off
                vr = float(np.sqrt(np.mean((d_g[mv] + fv - truth_v) ** 2)))
                self.history.append({"epoch": epoch, "loss": float(loss.item()), "val_rmse": vr})
                if vr < best:
                    best, best_state = vr, {k: v.clone() for k, v in net.state_dict().items()}
                    self.best_epoch = epoch
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            eps = net(x).cpu().numpy() * scale + off
        self.topography = np.where(water, d_g + eps, 0.0)
        return self.history

    def predict_matrix(self):
        return self.topography