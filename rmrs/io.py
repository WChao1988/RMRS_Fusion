"""Load the cut study-region archives; no Ocean2 or global files required."""

import numpy as np
from skimage import transform

from . import config as C
from . import utils


def load_region(key):
    with np.load(C.DATA_ROOT / f"{key}.npz") as z:
        ship = z["ship"].astype(np.float32)
        water = z["water"].astype(bool)
        gravity = {c: transform.resize(z["grav_" + c], C.GRID_SIZE, order=3)
                   for c in ("faa", "vgg", "east", "north")}
    return {"ship": ship, "water": water, **gravity}


def physical_lengths(area):
    lu, ld, ll, lr = area.bounds
    lon_mid, lat_mid = (ll + lr) / 2, (lu + ld) / 2
    longrkm = utils.points_distance((lu, lon_mid), (ld, lon_mid))
    longckm = utils.points_distance((lat_mid, ll), (lat_mid, lr))
    return longrkm, longckm


def split_ship(ship):
    fitval, test = utils.split_ship_by_blocks(
        ship, C.TEST_BLOCK, C.TEST_FRACTION, C.SPLIT_SEED)
    fit, val = utils.split_ship_by_blocks(
        fitval, C.VAL_BLOCK, C.VAL_FRACTION, C.VAL_SEED)
    return fit, val, test