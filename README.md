# RMRS | Bathymetry of the East China Sea shelf and Okinawa Trough

Multi-constraint remove-restore fusion of gravity and depth observations.
This release covers the two priors, their independent residual corrections and
the blended bathymetry. It does not include network checkpoints, unrelated
baselines or sensitivity runs.

## Quick start

The Zenodo bundle is self-contained. For a GitHub checkout, copy data/ and
output/ from the matching Zenodo bundle into the project root beside rmrs/.
Run from this directory in a Python environment with NumPy:

    python verify.py

This checks the archived grids and reproduces the error table without training.
For an optional training run install a compatible build of PyTorch first, then:

    python -m pip install -r requirements.txt
    python run.py --epochs 1 --out rerun_smoke
    python run.py --epochs 2000 --out rerun_full

Use a new destination for every run. One epoch tests execution only.
Full-grid training uses CUDA when available and may be slow on CPU.
The supplied output/ grids are the original experiment results. Training
can vary across platforms and library versions. The one-epoch integration
test used Python 3.12, NumPy 2.4.6, SciPy 1.18.1, scikit-image 0.26.0,
scikit-learn 1.5.1 and PyTorch 2.11.0+cu128.

## Inputs

Study bounds: 121-126 degrees east, 25-30 degrees north. Rows run north to
south and columns west to east. Working grid: 1200 x 1200 at 15 arcseconds.
Cell centers for zero-based row i and column j are
lat = 30 - (i + 0.5)/240 and lon = 121 + (j + 0.5)/240.

data/okinawa.npz contains the cropped model inputs, not global source grids.

- ship: GEBCO 2025 directly measured grid cells selected using TID codes
  10-17. Signed depths in meters, negative below sea level. Zero means missing.
- water: Boolean NOAA STAR water mask. True indicates water.
- grav_faa, grav_vgg, grav_east, grav_north: 300 x 300 grids at one arcminute.
  Free-air gravity anomaly (mGal), vertical gravity gradient (Eotvos), east
  and north deflection of the vertical (microradians). Resampled in rmrs/io.py.

Source portals: https://www.gebco.net/ ,
https://topex.ucsd.edu/pub/global_grav_1min_SWOT/ and
https://www.star.nesdis.noaa.gov/star/ . Respect the original providers'
attribution and redistribution terms.

data/splits.npz stores the original spatially blocked observation grids.
fit (95124), val (13762) and test (19510) have the same shape, units and
missing value convention as ship. The three disjoint grids sum to ship.
Only fit is used to derive the background, peaks and residual sounding targets.
The default sounding background uses normalized Gaussian interpolation with
an initial scale of 40 cells. GGM estimates regional gravity by piecewise
linear interpolation on a triangulation followed by Gaussian smoothing
(rmrs/linear_longwave.py). The published GGM parameters (density contrast 1.9 g/cm3 and smoothing
scale 2 cells) were selected on val. The original GGMPlus implementation
then refits GGM on fit + val. The training script follows that refit with
the selected parameters fixed. Validation also selects network checkpoints,
so it is not an independent evaluation set. Test depths are reserved for scoring.

## Archived output

Each file is a 1200 x 1200 NumPy float32 grid in signed meters on the working
grid. Values are archived without clipping or replacing land predictions.
For maps, always mask land. In particular the raw GGM field extends over land.
Some predictions are positive and should not be interpreted as measured elevations.

| File in output/ | Meaning | Overall RMSE (m) | Transition RMSE (m) |
| --- | --- | ---: | ---: |
| Gated_ParkO.npy | Gravity-driven prior before residual correction | 147.23 | 189.09 |
| Gated_ParkO_corrected.npy | Base expert | 92.45 | 142.63 |
| GGM.npy | Sounding-constrained prior before residual correction | 103.78 | 141.82 |
| GGM_corrected.npy | Transition expert | 100.79 | 141.47 |
| RMRS.npy | Blend of corrected experts | 83.43 | 112.19 |

Example for mapping in Python:

    import numpy as np
    water = np.load("data/okinawa.npz")["water"]
    depth = np.where(water, np.load("output/RMRS.npy"), np.nan)

Published scores use nonzero test cells excluding 120 cells on each edge
(8473 cells), without a second water-mask filter. This retains 93 test cells
where the observation grid and the water mask disagree. Transition uses
observed water depth 200 < D <= 2000 m (1860 cells). The ParkO gate uses
100-400 m of background depth. The transition expert weight rises from zero
to one at 150-200 m and falls from one to zero at 1400-1600 m of background
depth. These thresholds do not define the evaluation intervals.

## Funding

Supported by the National Natural Science Foundation of China.
