"""Remove-restore residual correction.

The network learns the discrepancy between ship soundings and a prior
bathymetry grid from multi-source gravity features, then adds the predicted
residual field back to the prior. Setting ``target_mode="direct"`` trains the
identical architecture to predict depth itself, which isolates the contribution
of the remove-restore formulation in the ablation.
"""

import copy

import numpy as np
import torch

from . import utils as es
from .filters import interior_mask

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

FEATURE_ORDER = ("faa", "vgg", "east", "north", "prior", "tri")


def build_features(gravity, prior, tri_window=5):
    """Stack the six predictors; TRI is computed from the prior topography."""
    return {
        "faa": gravity["faa"],
        "vgg": gravity["vgg"],
        "east": gravity["east"],
        "north": gravity["north"],
        "prior": prior,
        "tri": es.tri(prior, kernel_size=tri_window),
    }


class ResidualNet(torch.nn.Module):
    def __init__(self, in_channel=6, out_channel=16, kernel_size=3,
                 hidden_sizes=(64, 64, 64, 64, 64), dilations=(1,)):
        super().__init__()
        convs = []
        fan_in = in_channel
        for d in dilations:
            convs.append(torch.nn.Conv2d(fan_in, out_channel, kernel_size,
                                         padding=d * (kernel_size // 2), dilation=d,
                                         padding_mode="reflect"))
            fan_in = out_channel
        self.conv = torch.nn.Sequential(*convs)
        layers = []
        for i, width in enumerate(hidden_sizes):
            fan_in = out_channel if i == 0 else hidden_sizes[i - 1]
            layers.append(torch.nn.Linear(fan_in, width))
            layers.append(torch.nn.Tanh() if i == len(hidden_sizes) - 1 else torch.nn.ReLU())
        layers.append(torch.nn.Linear(hidden_sizes[-1], 1))
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, x):
        """x: (C, H, W) already standardised; returns (H, W)."""
        h = self.conv(x.unsqueeze(0)).permute(0, 2, 3, 1)
        return self.mlp(h).squeeze(-1).squeeze(0)


class ResidualCorrection:
    def __init__(self, feature_names=FEATURE_ORDER, target_mode="residual",
                 in_channel=None, out_channel=16, kernel_size=3,
                 hidden_sizes=(64, 64, 64, 64, 64), tri_window=5, seed=7, dilations=(1,)):
        self.feature_names = tuple(feature_names)
        self.target_mode = target_mode
        self.tri_window = tri_window
        self.seed = seed
        self.dilations = tuple(dilations)
        n_in = len(self.feature_names) if in_channel is None else in_channel
        torch.manual_seed(seed)
        self.net = ResidualNet(n_in, out_channel, kernel_size, hidden_sizes, dilations).to(DEVICE)
        self.topography = None
        self.history = []
        self.best_epoch = None
        self._scale = None
        self._offset = None

    def _stack(self, features):
        arr = np.stack([features[name] for name in self.feature_names], axis=0).astype(np.float32)
        tensor = torch.from_numpy(arr).to(DEVICE)
        mean = tensor.mean(dim=(1, 2), keepdim=True)
        std = tensor.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        return (tensor - mean) / std

    def fit(self, features, prior, ship_fit, ship_val=None, nround=2000, lr=1e-3,
            eval_every=50, margin=0.10, verbose=False):
        torch.manual_seed(self.seed)
        mask_fit = ship_fit != 0
        if self.target_mode == "residual":
            target = ship_fit[mask_fit] - prior[mask_fit]
        else:
            target = ship_fit[mask_fit]
        self._offset = float(target.mean())
        self._scale = float(target.std())
        scaled = (target - self._offset) / self._scale

        x = self._stack(features)
        y = torch.from_numpy(scaled.astype(np.float32)).to(DEVICE)
        idx_fit = torch.from_numpy(np.flatnonzero(mask_fit)).to(DEVICE)

        mask_val = None if ship_val is None else (ship_val != 0) & interior_mask(ship_val.shape, margin)
        if mask_val is not None and mask_val.any():
            truth_val = ship_val[mask_val]
            idx_val = torch.from_numpy(np.flatnonzero(mask_val)).to(DEVICE)
        else:
            truth_val, idx_val = None, None

        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        criterion = torch.nn.MSELoss()
        best_score, best_state = np.inf, None
        self.history = []

        for epoch in range(1, nround + 1):
            self.net.train()
            optimizer.zero_grad(set_to_none=True)
            pred = self.net(x).reshape(-1)[idx_fit]
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()

            if epoch % eval_every == 0 or epoch == nround:
                entry = {"epoch": epoch, "train_loss": float(loss.item())}
                if idx_val is not None:
                    self.net.eval()
                    with torch.no_grad():
                        field = self.net(x).reshape(-1)[idx_val].cpu().numpy()
                    field = field * self._scale + self._offset
                    if self.target_mode == "residual":
                        field = field + prior[mask_val]
                    entry["val_rmse"] = float(np.sqrt(np.mean((field - truth_val) ** 2)))
                    if entry["val_rmse"] < best_score:
                        best_score = entry["val_rmse"]
                        best_state = copy.deepcopy(self.net.state_dict())
                        self.best_epoch = epoch
                self.history.append(entry)
                if verbose:
                    print(f"  epoch {epoch}/{nround} loss={entry['train_loss']:.4f} "
                          f"val_rmse={entry.get('val_rmse', float('nan')):.2f}", flush=True)

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        with torch.no_grad():
            field = self.net(x).cpu().numpy() * self._scale + self._offset
        self.topography = prior + field if self.target_mode == "residual" else field
        return self.history

    def predict_matrix(self):
        return self.topography

    def predict(self, mask):
        return self.topography[mask]