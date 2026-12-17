"""Local CSV input and the image transforms used by the research notebook."""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T

from .features import GEOMETRY_COLUMNS, RADIO_COLUMNS, FeatureScaler, build_features

NUM_CLASSES = 32


def labels_from_received_power(power: np.ndarray) -> np.ndarray:
    """Downsample the 64-beam vector by taking even-indexed entries, then argmax."""
    values = np.asarray(power)
    if values.ndim != 2 or values.shape[1] != 64 or not np.isfinite(values).all():
        raise ValueError("Received-power array must be finite with shape (N, 64)")
    return values[:, ::2].argmax(axis=1)


def image_transform(training: bool = False, spatial_augmentation: bool = True):
    operations = [T.Resize((256, 256))]
    if training:
        operations += [
            T.RandomResizedCrop(224, scale=(0.90, 1.0)) if spatial_augmentation else T.CenterCrop(224),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
        ]
        if spatial_augmentation:
            operations.append(T.RandomRotation(degrees=5))
    else:
        operations.append(T.CenterCrop(224))
    operations += [T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)]
    if training:
        operations.append(T.RandomErasing(p=0.10, scale=(0.01, 0.06), ratio=(0.3, 3.3)))
    return T.Compose(operations)


def read_partition(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path).resolve()
    frame = pd.read_csv(path)
    required = {"sample_id", "image_path", "x", "y", "label"}
    if not required.issubset(frame):
        raise ValueError(f"Missing columns: {sorted(required - set(frame))}")
    labels = pd.to_numeric(frame["label"], errors="raise")
    if labels.isna().any() or not ((labels == labels.astype(int)) & labels.between(0, 31)).all():
        raise ValueError("Labels must be integer beam IDs in [0, 31]")
    frame["label"] = labels.astype(int)
    frame["image_path"] = frame["image_path"].map(
        lambda p: str((path.parent / str(p)).resolve()))
    return build_features(frame)


def prepare_partitions(train_csv, test_csv):
    train, test = read_partition(train_csv), read_partition(test_csv)
    if set(train["sample_id"]) & set(test["sample_id"]):
        raise ValueError("Train/test sample IDs overlap")
    if set(train["image_path"]) & set(test["image_path"]):
        raise ValueError("Train/test image paths overlap")
    scaler = FeatureScaler.fit(train)
    return scaler.transform(train), scaler.transform(test), scaler


class BeamDataset(Dataset):
    """Returns (RGB, geometry_15, synthetic_proxy_11, zero-based beam_id)."""
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row["image_path"]) as image:
            rgb = self.transform(image.convert("RGB"))
        geometry = torch.tensor(row[GEOMETRY_COLUMNS].to_numpy(dtype=np.float32))
        proxy = torch.tensor(row[RADIO_COLUMNS].to_numpy(dtype=np.float32))
        return rgb, geometry, proxy, torch.tensor(int(row["label"]), dtype=torch.long)
