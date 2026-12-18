"""Validate the archived inputs and report RMSE in metres. Only NumPy is required."""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
z = np.load(root / "data/okinawa.npz")
s = np.load(root / "data/splits.npz")
y = s["test"]
assert sum(np.count_nonzero(x) for x in s.values()) == np.count_nonzero(z["ship"])
assert np.array_equal(sum(s.values()), z["ship"])
mask = np.zeros_like(y, dtype=bool)
mask[120:-120, 120:-120] = True
mask &= y != 0
transition = mask & (y >= -2000) & (y < -200)
assert (mask.sum(), transition.sum()) == (8473, 1860)
print("Field,overall_rmse_m,transition_rmse_m")
for name, expected in [
    ("Gated_ParkO", (147.23, 189.09)), ("Gated_ParkO_corrected", (92.45, 142.63)),
    ("GGM", (103.78, 141.82)), ("GGM_corrected", (100.79, 141.47)),
    ("RMRS", (83.43, 112.19))
]:
    p = np.load(root / "output" / (name+".npy"))
    assert p.shape == y.shape == (1200, 1200) and np.isfinite(p).all()
    errors = p.astype(float) - y
    scores = tuple(round(float(np.sqrt(np.mean(errors[m]**2))), 2) for m in (mask, transition))
    print(name, *scores, sep=",")
    assert scores == expected
