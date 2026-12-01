"""DinoFarmer M6: DINOv3, QKV LoRA, WLMA, and WS cascade decoding."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import DINOv3MultiLayer
from .decoder import ViTMergeDecoder, _gn_groups


class WeightedLayerAggregator(nn.Module):
    def __init__(self, in_dim: int, grid_size: tuple[int, int], *, weighted: bool = True) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.weighted = weighted
        self.norms = nn.ModuleList(nn.LayerNorm(in_dim) for _ in range(4))
        self.projs = nn.ModuleList(nn.Linear(in_dim, 256) for _ in range(4))
        if weighted:
            self.layer_weight_logits = nn.Parameter(torch.zeros(4))
        self.fuse = nn.Sequential(
            nn.Conv2d(1024, 256, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(256), 256),
            nn.GELU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(256), 256),
            nn.GELU(),
        )

    def forward(self, tokens: list[torch.Tensor]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        height, width = self.grid_size
        maps = [
            proj(norm(token)).transpose(1, 2).reshape(token.shape[0], 256, height, width)
            for token, norm, proj in zip(tokens, self.norms, self.projs)
        ]
        features = maps
        if self.weighted:
            weights = torch.softmax(self.layer_weight_logits, dim=0)
            features = [feat * weights[i] for i, feat in enumerate(maps)]
        return self.fuse(torch.cat(features, dim=1)), maps


class MaskHead(nn.Module):
    """Binary mask logits."""

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(min(32, in_ch // 2), in_ch // 2),
            nn.GELU(),
            nn.Conv2d(in_ch // 2, 1, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.conv(feat)  # [B, 1, H, W] logits


class DinoFarmer(nn.Module):
    """Original M6 model. Returns foreground logits under `mask_logits`."""

    def __init__(
        self, weights_path: str | None = None, image_size: int = 512, grad_checkpointing: bool = True,
        *, paper_backbone: bool = False, rank: int = 8, decoder_mode: str = "ws_cascade",
        upsample_mode: str = "dysample", weighted: bool = True,
    ) -> None:
        super().__init__()
        if image_size < 16 or image_size % 16:
            raise ValueError("image_size must be a positive multiple of 16")
        self.image_size = image_size
        variant = (
            {"model_name": "vit_large_patch16_dinov3.lvd1689m", "out_layers": (4, 8, 16, 23)}
            if paper_backbone else {}
        )
        self.backbone = DINOv3MultiLayer(weights_path, grad_checkpointing, rank=rank, **variant)
        grid = image_size // self.backbone.patch_size
        self.aggregator = WeightedLayerAggregator(self.backbone.embed_dim, (grid, grid), weighted=weighted)
        self.vit_merge_decoder = ViTMergeDecoder(
            256, 64, upsample_mode=upsample_mode, mode=decoder_mode,
            freeze_unused=not paper_backbone,
        )
        self.mask_head = MaskHead(64)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        target = (self.image_size, self.image_size)
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[-2:] != target:
            raise ValueError(f"expected RGB input of shape [B, 3, {target[0]}, {target[1]}]")
        fused, layer_maps = self.aggregator(self.backbone(x))
        features = self.vit_merge_decoder(fused, layer_maps)
        if features.shape[-2:] != target:
            features = F.interpolate(features, size=target, mode="bilinear", align_corners=False)
        return {"mask_logits": self.mask_head(features)}
