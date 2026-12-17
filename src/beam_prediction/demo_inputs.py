"""Deterministic illustrative inputs for the public demonstration, not research data."""
import numpy as np
import pandas as pd
from PIL import Image

from .features import build_features, FeatureScaler, GEOMETRY_COLUMNS, RADIO_COLUMNS


def reference_scaler():
    """Fit on a fixed artificial trajectory grid, never on the user's query."""
    rows = [
        {"sample_id": 5*b+s, "block_id": b, "x": -1+0.5*s,
         "y": -0.75+0.5*b+0.1*s}
        for b in range(4) for s in range(5)
    ]
    return FeatureScaler.fit(build_features(pd.DataFrame(rows)))


def demo_features(x: float, y: float, previous=None):
    """Return the raw and model-ready feature row for an artificial query."""
    rows = [{"sample_id": 1, "block_id": 0, "x": x, "y": y}]
    if previous is not None:
        rows.insert(0, {"sample_id": 0, "block_id": 0,
                        "x": previous[0], "y": previous[1]})
    raw = build_features(pd.DataFrame(rows))
    normalized = reference_scaler().transform(raw)
    return raw.iloc[-1], normalized.iloc[-1][GEOMETRY_COLUMNS], normalized.iloc[-1][RADIO_COLUMNS]


def sample_image(size: int = 256):
    """Artificial RGB checker-gradient, not a recorded camera frame."""
    y, x = np.mgrid[:size, :size] / max(1, size-1)
    check = ((x*8).astype(int) + (y*8).astype(int)) % 2
    rgb = np.stack([35+160*x, 60+130*(1-y), 95+80*check], axis=-1)
    return Image.fromarray(rgb.astype(np.uint8), "RGB")
