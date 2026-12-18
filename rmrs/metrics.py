"""Accuracy metrics and depth-stratified error tables."""

import numpy as np

from .filters import interior_mask


def error_metrics(prediction, truth):
    """Bias, STD, MAE, RMSE, Pearson correlation and MAPE on paired samples."""
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    residual = prediction - truth
    bias = float(residual.mean())
    std = float(residual.std())
    mae = float(np.abs(residual).mean())
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    if prediction.std() > 0 and truth.std() > 0:
        corr = float(np.corrcoef(prediction, truth)[0, 1])
    else:
        corr = float("nan")
    mape = float(np.mean(np.abs(residual / truth)) * 100.0)
    return {"n": int(truth.size), "bias": bias, "std": std, "mae": mae,
            "rmse": rmse, "corr": corr, "mape": mape}


def evaluate_on_mask(prediction_grid, ship_grid, margin=0.10):
    mask = (ship_grid != 0) & interior_mask(ship_grid.shape, margin)
    return error_metrics(prediction_grid[mask], ship_grid[mask])


def relative_improvement(baseline, corrected):
    """Percentage reduction of each error metric; positive means improvement."""
    out = {}
    for key in ("std", "mae", "rmse", "mape"):
        base = baseline[key]
        out["i" + key] = float((base - corrected[key]) / base * 100.0) if base else float("nan")
    return out


def depth_bin_table(predictions, ship_grid, edges, margin=0.10):
    """Per-interval metrics for every method, with the sample count retained.

    ``predictions`` maps a method name to a full prediction grid. Bins are
    half-open [lo, hi) on the observed (negative) depth.
    """
    mask = (ship_grid != 0) & interior_mask(ship_grid.shape, margin)
    truth = ship_grid[mask]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (truth >= lo) & (truth < hi)
        if sel.sum() < 10:
            continue
        row = {"interval": (lo, hi), "n": int(sel.sum())}
        for name, grid in predictions.items():
            row[name] = error_metrics(grid[mask][sel], truth[sel]) if sel.any() else None
        rows.append(row)
    return rows


def residual_vs_depth(prediction_grid, ship_grid):
    mask = ship_grid != 0
    return ship_grid[mask], prediction_grid[mask] - ship_grid[mask]


def depth_trend(prediction_grid, ship_grid, margin=0.10):
    """Slope of residual against observed depth, in metres per kilometre.

    A non-zero slope is the signature of relief compression: the inversion is too
    shallow in deep water and too deep in shallow water. Zero means the residual
    carries no depth-dependent systematic component.
    """
    mask = (ship_grid != 0) & interior_mask(ship_grid.shape, margin)
    truth = ship_grid[mask].astype(np.float64)
    residual = prediction_grid[mask].astype(np.float64) - truth
    if truth.size < 3 or truth.std() == 0:
        return float("nan")
    slope = np.polyfit(truth / 1000.0, residual, 1)[0]
    return float(slope)