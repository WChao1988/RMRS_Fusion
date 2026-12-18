"""Configuration for the standalone remove-restore fusion experiment."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "output"

GRID_SIZE = (1200, 1200)   # 15 arc-second working grid
GRAVITY_NATIVE = (300, 300)  # 1 arc-minute source sampling

TEST_BLOCK = 60
TEST_FRACTION = 0.15
VAL_BLOCK = 60
VAL_FRACTION = 0.15
SPLIT_SEED = 20260101
VAL_SEED = 20260102
EVAL_MARGIN = 0.10


@dataclass(frozen=True)
class StudyArea:
    key: str
    label: str
    lat_up: float
    lat_down: float
    lon_left: float
    lon_right: float

    @property
    def bounds(self):
        return self.lat_up, self.lat_down, self.lon_left, self.lon_right


AREAS = (
    StudyArea("okinawa", "Okinawa", 30, 25, 121, 126),
)
AREA_BY_KEY = {a.key: a for a in AREAS}
FUSION_AREA = "okinawa"

# Fusion hyper-parameters (settled by the controlled sweeps).
GATE_LO = 100.0
GATE_HI = 400.0
GA_DEEP = 60.0
BG_SIGMA = 40
PEAK_WINDOW = 15
PEAK_PROMINENCE = 30.0
PEAK_MAX_DEPTH = -300.0
COAST_CELLS = 2
PEAK_WEIGHT = 3.0
COAST_WEIGHT = 2.0
REGIME_LO = 150.0
REGIME_HI = 1600.0
EPOCHS = 2000
LR = 1e-3
SEED = 7

GGM_DELTA_RHO = tuple(x / 10.0 for x in range(9, 22, 2))
GGM_SIGMA = (1, 2, 4, 8, 16, 32, 64)
