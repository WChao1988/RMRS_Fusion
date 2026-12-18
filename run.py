"""Retrain both experts without overwriting the published grids."""
import argparse
from pathlib import Path
import numpy as np
from rmrs import config as C, io
from rmrs.constraints import coast_distance, ship_background
from rmrs.ggm import GGMModel
from rmrs.fusion import Fusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    parser.add_argument("--out", type=Path, default=C.PROJECT_ROOT / "rerun")
    args = parser.parse_args()
    if args.epochs < 1 or args.out.exists():
        parser.error("Choose positive epochs and a new output directory.")
    d = io.load_region(C.FUSION_AREA)
    with np.load(C.DATA_ROOT / "splits.npz") as splits:
        fit, val = splits["fit"], splits["val"]
    water = d["water"]
    coast = coast_distance(water)
    lengths = io.physical_lengths(C.AREA_BY_KEY[C.FUSION_AREA])
    # Validation-selected density contrast and smoothing scale from the study.
    model = GGMModel(1.9, 2)
    model.fit(d["faa"], fit + val)  # Match the final refit in GGMPlus.fit.
    ggm = model.predict_matrix()

    def train(prior):
        expert = Fusion(gate_lo=C.GATE_LO, gate_hi=C.GATE_HI, ga_width=C.GA_DEEP,
                        bg_sigma=C.BG_SIGMA, seed=C.SEED, prior_override=prior)
        expert.fit(d, fit, val, water, coast, *lengths, nround=args.epochs,
                   lr=C.LR, margin=C.EVAL_MARGIN)
        print("Selected epoch", expert.best_epoch, flush=True)
        return expert

    base = train(None)
    trans = train(ggm)
    depth = np.abs(ship_background(fit, C.BG_SIGMA))
    w = np.clip((depth-C.REGIME_LO)/50., 0, 1) * np.clip((C.REGIME_HI-depth)/200., 0, 1)
    b, t = base.predict_matrix(), trans.predict_matrix()
    fields = {"Gated_ParkO": base.d_g, "Gated_ParkO_corrected": b,
              "GGM": ggm, "GGM_corrected": t, "RMRS": np.where(water, (1-w)*b+w*t, 0.)}
    args.out.mkdir(parents=True)
    for name, field in fields.items():
        np.save(args.out / (name+".npy"), field.astype(np.float32))


if __name__ == "__main__":
    main()

