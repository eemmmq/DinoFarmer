"""Light-weight joint transforms for binary farmland segmentation."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


# ImageNet / DINOv3 default normalisation
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class JointTransform:
    """Training transform: HFlip + VFlip + 90-rotation + color jitter.

    Operates on sample dict {"image": HxWx3 uint8, "mask": HxW uint8, ...}.
    """

    def __init__(
        self,
        hflip: float = 0.5,
        vflip: float = 0.5,
        rot90: float = 0.5,
        color_jitter: float = 0.3,
        strong: bool = False,
    ) -> None:
        self.hflip = hflip
        self.vflip = vflip
        self.rot90 = rot90
        self.color_jitter = color_jitter
        self.strong = strong

    def __call__(self, sample: dict) -> dict:
        rng = np.random
        img = sample["image"]
        mask = sample.get("mask")

        if rng.rand() < self.hflip:
            img = img[:, ::-1, :]
            if mask is not None:
                mask = mask[:, ::-1]
        if rng.rand() < self.vflip:
            img = img[::-1, :, :]
            if mask is not None:
                mask = mask[::-1, :]
        if rng.rand() < self.rot90:
            k = int(rng.randint(1, 4))
            img = np.rot90(img, k, axes=(0, 1))
            if mask is not None:
                mask = np.rot90(mask, k, axes=(0, 1))
        img = np.ascontiguousarray(img)
        if mask is not None:
            mask = np.ascontiguousarray(mask)

        if self.color_jitter > 0 and rng.rand() < 0.8:
            img = _color_jitter(img, amount=self.color_jitter)

        if self.strong:
            # stronger for FixMatch
            if rng.rand() < 0.5:
                img = _color_jitter(img, amount=0.5)
            if rng.rand() < 0.5:
                img = _gaussian_blur(img, sigma=float(rng.uniform(0.3, 1.2)))

        sample["image"] = _to_tensor_normalize(img)
        if mask is not None:
            sample["mask"] = torch.from_numpy(mask.astype(np.int64))
        return sample


class EvalTransform:
    """Validation / test transform: just normalise."""

    def __call__(self, sample: dict) -> dict:
        sample["image"] = _to_tensor_normalize(sample["image"])
        mask = sample.get("mask")
        if mask is not None:
            sample["mask"] = torch.from_numpy(mask.astype(np.int64))
        return sample


# -----------------------------------------------------------------------------
def _to_tensor_normalize(img: np.ndarray) -> torch.Tensor:
    x = img.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))
    return torch.from_numpy(x)


def _color_jitter(img: np.ndarray, amount: float = 0.3) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    # brightness
    x = x * (1 + np.random.uniform(-amount, amount))
    # contrast
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * (1 + np.random.uniform(-amount, amount)) + mean
    # saturation (approx)
    gray = x.mean(axis=2, keepdims=True)
    x = (x - gray) * (1 + np.random.uniform(-amount, amount)) + gray
    x = np.clip(x, 0, 1)
    return (x * 255).astype(np.uint8)


def _gaussian_blur(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    # separable blur using numpy; lightweight, no scipy dep
    k = max(3, int(2 * round(3 * sigma) + 1))
    ax = np.arange(-(k // 2), k // 2 + 1, dtype=np.float32)
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    out = img.astype(np.float32)
    # horizontal
    pad = k // 2
    tmp = np.pad(out, ((0, 0), (pad, pad), (0, 0)), mode="reflect")
    out = sum(g[i] * tmp[:, i : i + img.shape[1], :] for i in range(k))
    # vertical
    tmp = np.pad(out, ((pad, pad), (0, 0), (0, 0)), mode="reflect")
    out = sum(g[i] * tmp[i : i + img.shape[0], :, :] for i in range(k))
    return np.clip(out, 0, 255).astype(np.uint8)
