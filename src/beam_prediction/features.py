"""Planar geometry and synthetic position-derived (not measured CSI) features."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

GEOMETRY_COLUMNS = [
    "x", "y", "r", "theta", "sin_theta", "cos_theta", "x2", "y2", "xy",
    "dx", "dy", "displacement", "heading", "sin_heading", "cos_heading",
]
# Notebook column "speed" is renamed to displacement: no timestamp division.
PROXY_COLUMNS = [
    "csi_real_proxy", "csi_imag_proxy", "csi_abs_proxy", "csi_phase_proxy",
    "csi_phase_sin", "csi_phase_cos", "phase_shift_proxy", "path_loss_proxy",
    "log_distance", "channel_real_proxy", "channel_imag_proxy",
]
RADIO_COLUMNS = ["csi_index_0_1"] + [
    f"{name}_norm_0_1" for name in PROXY_COLUMNS if name != "csi_abs_proxy"
]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Construct features within a split, ordered by sample_id.

    Supply block_id to represent genuine acquisition blocks. With no block_id,
    each sample is its own block (zero displacement), as in the stratified
    notebook split. No altitude or time-normalized velocity enters the model.
    """
    required = {"sample_id", "x", "y"}
    if not required.issubset(frame):
        raise ValueError(f"Missing columns: {sorted(required - set(frame))}")
    out = frame.copy()
    ids = pd.to_numeric(out["sample_id"], errors="raise")
    if ids.isna().any() or not np.isfinite(ids.to_numpy()).all() or not (ids == ids.astype(int)).all():
        raise ValueError("sample_id must contain finite integer identifiers")
    out["sample_id"] = ids.astype(int)
    out = out.sort_values("sample_id").reset_index(drop=True)
    if out["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id within a partition")
    if "block_id" not in out:
        out["block_id"] = out["sample_id"]
    if out["block_id"].isna().any():
        raise ValueError("block_id must be nonmissing")
    out[["x", "y"]] = out[["x", "y"]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(out[["x", "y"]].to_numpy()).all():
        raise ValueError("Coordinates must be finite")
    x, y = out["x"], out["y"]
    out["r"] = np.hypot(x, y)
    out["theta"] = np.arctan2(y, x)
    out["sin_theta"], out["cos_theta"] = np.sin(out["theta"]), np.cos(out["theta"])
    out["x2"], out["y2"], out["xy"] = x**2, y**2, x*y
    group = out.groupby("block_id", sort=False)
    out["dx"], out["dy"] = group["x"].diff().fillna(0), group["y"].diff().fillna(0)
    out["displacement"] = np.hypot(out["dx"], out["dy"])
    out["heading"] = np.arctan2(out["dy"], out["dx"])
    out["sin_heading"], out["cos_heading"] = np.sin(out["heading"]), np.cos(out["heading"])

    out["csi_real_proxy"], out["csi_imag_proxy"] = x, y
    out["csi_abs_proxy"], out["csi_phase_proxy"] = out["r"], out["theta"]
    out["csi_phase_sin"], out["csi_phase_cos"] = out["sin_theta"], out["cos_theta"]
    # Linear range argument; only its sine/cosine are periodic.
    out["phase_shift_proxy"] = 2*np.pi*out["r"] / 1.0
    out["path_loss_proxy"] = 1/(out["r"] + 1e-6)
    out["log_distance"] = np.log1p(out["r"])
    out["channel_real_proxy"] = out["path_loss_proxy"] * np.cos(out["phase_shift_proxy"])
    out["channel_imag_proxy"] = out["path_loss_proxy"] * np.sin(out["phase_shift_proxy"])
    return out


@dataclass
class FeatureScaler:
    """Fit geometry z-scores and absolute proxy min-max ranges on train only."""
    mean: pd.Series
    std: pd.Series
    proxy_min: pd.Series
    proxy_range: pd.Series

    @classmethod
    def fit(cls, train: pd.DataFrame) -> "FeatureScaler":
        geo = train[GEOMETRY_COLUMNS]
        proxy = train[PROXY_COLUMNS].abs()
        low, high = proxy.min(), proxy.max()
        return cls(geo.mean(), geo.std().fillna(0).replace(0, 1),
                   low, (high-low).replace(0, 1))

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        result[GEOMETRY_COLUMNS] = (frame[GEOMETRY_COLUMNS] - self.mean) / self.std
        norm = ((frame[PROXY_COLUMNS].abs() - self.proxy_min) / self.proxy_range).clip(0, 1)
        for name in PROXY_COLUMNS:
            result[f"{name}_norm_0_1"] = norm[name]
        result["csi_index_0_1"] = norm["csi_abs_proxy"]
        return result
