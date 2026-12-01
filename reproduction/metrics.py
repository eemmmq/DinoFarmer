"""Segmentation metrics: IoU, F1, Boundary-F1, accumulated across an epoch."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


class BinarySegMetrics:
    """Running IoU / F1 / Boundary-F1 / accuracy for binary segmentation."""

    def __init__(self, boundary_tolerance: int = 3) -> None:
        self.boundary_tol = boundary_tolerance
        self.reset()

    def reset(self) -> None:
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0
        self.b_tp = 0.0
        self.b_fp = 0.0
        self.b_fn = 0.0

    # ------------------------------------------------------------------
    @torch.no_grad()
    def update(self, pred_logits: torch.Tensor, target: torch.Tensor) -> None:
        """
        pred_logits: [B,1,H,W] or [B,H,W] raw logits
        target:      [B,H,W] int64 in {0,1}
        """
        if pred_logits.dim() == 4:
            pred_logits = pred_logits.squeeze(1)
        pred = (torch.sigmoid(pred_logits) > 0.5).to(torch.uint8)
        tgt = target.to(torch.uint8)

        tp = ((pred == 1) & (tgt == 1)).sum().item()
        fp = ((pred == 1) & (tgt == 0)).sum().item()
        fn = ((pred == 0) & (tgt == 1)).sum().item()
        tn = ((pred == 0) & (tgt == 0)).sum().item()
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += tn

        # Boundary metrics
        pb = _extract_boundary(pred)
        tb = _extract_boundary(tgt)
        pb_dil = _dilate(pb, iters=self.boundary_tol)
        tb_dil = _dilate(tb, iters=self.boundary_tol)
        # boundary TP/FP/FN
        b_tp = ((pb == 1) & (tb_dil == 1)).sum().item()
        b_fp = ((pb == 1) & (tb_dil == 0)).sum().item()
        b_fn = ((tb == 1) & (pb_dil == 0)).sum().item()
        self.b_tp += b_tp
        self.b_fp += b_fp
        self.b_fn += b_fn

    def compute(self) -> Dict[str, float]:
        eps = 1e-8
        iou_pos = self.tp / (self.tp + self.fp + self.fn + eps)
        iou_neg = self.tn / (self.tn + self.fp + self.fn + eps)
        miou = (iou_pos + iou_neg) / 2
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        oa = (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps)

        b_prec = self.b_tp / (self.b_tp + self.b_fp + eps)
        b_rec = self.b_tp / (self.b_tp + self.b_fn + eps)
        bf1 = 2 * b_prec * b_rec / (b_prec + b_rec + eps)

        return {
            "IoU": iou_pos,
            "mIoU": miou,
            "F1": f1,
            "Precision": precision,
            "Recall": recall,
            "OA": oa,
            "BoundaryF1": bf1,
        }


# -----------------------------------------------------------------------------
def _extract_boundary(x: torch.Tensor) -> torch.Tensor:
    """x: [B,H,W] uint8 in {0,1}. Returns boundary map via 3x3 dilate - erode."""
    m = x.float().unsqueeze(1)
    k = torch.ones(1, 1, 3, 3, device=m.device, dtype=m.dtype)
    dil = (F.conv2d(m, k, padding=1) > 0).float()
    ero = (F.conv2d(m, k, padding=1) >= 9).float()
    b = (dil - ero).clamp(0, 1).to(torch.uint8).squeeze(1)
    return b


def _dilate(x: torch.Tensor, iters: int = 3) -> torch.Tensor:
    m = x.float().unsqueeze(1)
    k = torch.ones(1, 1, 3, 3, device=m.device, dtype=m.dtype)
    for _ in range(iters):
        m = (F.conv2d(m, k, padding=1) > 0).float()
    return m.to(torch.uint8).squeeze(1)
