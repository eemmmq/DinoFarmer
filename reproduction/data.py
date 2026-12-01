"""Manifest-backed inputs with fixed split membership and ordering."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .transforms import EvalTransform, JointTransform

SPLITS_DIR = Path(__file__).with_name("splits")
CASES = ("fgfd", "guangdong", "hunan", "ningxia", "yunnan", "anhui")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_id(case: str) -> str:
    # Use normalized line endings so a Windows checkout keeps the same ID.
    return hashlib.sha256((SPLITS_DIR / f"{case}.csv").read_text().encode()).hexdigest()


def rows_for(case: str, split: str) -> list[tuple[str, str]]:
    with (SPLITS_DIR / f"{case}.csv").open(newline="", encoding="utf-8") as handle:
        rows = [(r["image"], r["mask"]) for r in csv.DictReader(handle) if r["split"] == split]
    if not rows:
        raise ValueError(f"No {split} entries for {case}")
    return rows


def audit(root: Path, case: str, splits: tuple[str, ...]) -> dict[str, int]:
    expected = json.loads((SPLITS_DIR / "integrity.json").read_text())[case]
    counts = {}
    for split in splits:
        rows = rows_for(case, split)
        paths = sorted({path for pair in rows for path in pair})
        digest = hashlib.sha256()
        for path in paths:
            digest.update(f"{path}\t{sha256(root / path)}\n".encode())
        if len(rows) != expected[split]["count"] or digest.hexdigest() != expected[split]["sha256"]:
            raise ValueError(f"{case}/{split}: data differ from the reference release bytes")
        counts[split] = len(rows)
    return counts


class Farmland(torch.utils.data.Dataset):
    def __init__(self, root: Path, case: str, split: str) -> None:
        self.root = root
        self.case = case
        self.rows = rows_for(case, split)
        self.transform = JointTransform() if split == "train" else EvalTransform()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.rows[index]
        with Image.open(self.root / image) as handle:
            image_array = np.asarray(
                handle.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        with Image.open(self.root / mask) as handle:
            if self.case == "fgfd" or handle.mode not in {"RGB", "P"}:
                handle = handle.convert("L")
            pixels = np.asarray(handle, dtype=np.uint8)
            foreground = (pixels > 0).any(axis=-1) if pixels.ndim == 3 else pixels > 0
        label = Image.fromarray(foreground.astype(np.uint8))
        mask_array = np.asarray(label.resize((512, 512), Image.Resampling.NEAREST))
        sample = self.transform({"image": image_array, "mask": mask_array})
        return sample["image"], sample["mask"]
