"""Original M6 weighted-sum cascade and DySample upsampling."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """Conv -> BatchNorm -> ReLU, matching DBBANet's ConvBNAct."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _normal_init(module, mean=0.0, std=1.0, bias=0.0) -> None:
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight, mean, std)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def _constant_init(module, val, bias=0.0) -> None:
    if hasattr(module, "weight") and module.weight is not None:
        nn.init.constant_(module.weight, val)
    if hasattr(module, "bias") and module.bias is not None:
        nn.init.constant_(module.bias, bias)


def _gn_groups(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class UM2WeightedFusion(nn.Module):
    """UM2Former-style weighted fusion for same-scale decoder branches.

    The original UM2Former `WS` module fuses an upsampled decoder token stream
    with a skip token stream using two learnable positive weights normalized to
    sum to one. Here we adapt that idea to same-resolution 2D feature maps:
    a local s8 branch and a semantic s8 branch are combined by normalized
    learnable scalars, then lightly post-processed.
    """

    def __init__(self, channels: int, eps: float = 1e-8, weight_mode: str = "learned") -> None:
        super().__init__()
        if weight_mode not in {"learned", "equal"}:
            raise ValueError("WS weight_mode must be learned|equal")
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=weight_mode == "learned")
        self.eps = eps
        self.post = nn.Sequential(
            nn.GroupNorm(_gn_groups(channels), channels),
            nn.GELU(),
            ConvBNAct(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, local_feat: torch.Tensor, semantic_feat: torch.Tensor) -> torch.Tensor:
        if local_feat.shape[-2:] != semantic_feat.shape[-2:]:
            semantic_feat = F.interpolate(
                semantic_feat,
                size=local_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        weights = F.relu(self.weights)
        fuse_weights = weights / (weights.sum(dim=0) + self.eps)
        out = fuse_weights[0] * local_feat + fuse_weights[1] * semantic_feat
        return self.post(out)


class UM2WSCascadeDecoder(nn.Module):
    """UM2Former-style progressive WS fusion over tapped ViT layer maps.

    Start from the aggregated s16 feature, then fuse sequentially with:
      1. the penultimate tapped layer
      2. the third-from-last tapped layer
      3. the shallowest tapped layer
    Finally upsample to s8 for the mask head path.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        upsample_mode: str = "bilinear",
        base_from_last: bool = False,
        weight_mode: str = "learned",
    ) -> None:
        super().__init__()
        self.upsample_mode = upsample_mode
        self.base_from_last = base_from_last
        self.base_proj = ConvBNAct(in_ch, in_ch, kernel_size=3, padding=1)
        self.ws43 = UM2WeightedFusion(in_ch, weight_mode=weight_mode)
        self.ws432 = UM2WeightedFusion(in_ch, weight_mode=weight_mode)
        self.ws4321 = UM2WeightedFusion(in_ch, weight_mode=weight_mode)
        if upsample_mode == "bilinear":
            self.up_64 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.up_128 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.up_256 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        elif upsample_mode == "dysample":
            self.up_64 = UpsampleModule(in_ch, mode="dySample")
            self.up_128 = UpsampleModule(in_ch, mode="dySample")
            self.up_256 = UpsampleModule(in_ch, mode="dySample")
        else:
            raise ValueError(
                f"UM2WSCascadeDecoder only supports bilinear or dysample, got {upsample_mode}"
            )
        self.up_refine_64 = ConvBNAct(in_ch, in_ch, kernel_size=3, padding=1)
        self.up_refine_128 = ConvBNAct(in_ch, in_ch, kernel_size=3, padding=1)
        self.up_refine_256 = nn.Sequential(
            ConvBNAct(in_ch, out_ch, kernel_size=1, padding=0),
            ConvBNAct(out_ch, out_ch, kernel_size=3, padding=1),
        )

    def forward(self, feat_s16: torch.Tensor, layer_maps: list[torch.Tensor]) -> torch.Tensor:
        if layer_maps is None or len(layer_maps) != 4:
            raise ValueError("UM2WSCascadeDecoder expects 4 projected layer maps")
        base = layer_maps[3] if self.base_from_last else feat_s16
        x = self.base_proj(base)
        # layer_maps are ordered shallow -> deep
        x = self.ws43(x, layer_maps[2])
        x = self.up_64(x)   # 32 -> 64
        x = self.up_refine_64(x)

        layer8 = F.interpolate(layer_maps[1], size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = self.ws432(x, layer8)
        x = self.up_128(x)   # 64 -> 128
        x = self.up_refine_128(x)

        layer4 = F.interpolate(layer_maps[0], size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = self.ws4321(x, layer4)
        x = self.up_256(x)   # 128 -> 256
        return self.up_refine_256(x)


class DySample(nn.Module):
    """Dynamic upsampling adapted from GLMambaNet12."""

    def __init__(self, in_channels: int, scale: int = 2, style: str = "lp", groups: int = 4, dyscope: bool = False):
        super().__init__()
        self.scale = scale
        self.style = style
        self.groups = groups
        if style not in ("lp", "pl"):
            raise ValueError(f"unknown DySample style: {style}")
        if style == "pl":
            if in_channels < scale ** 2 or in_channels % (scale ** 2) != 0:
                raise ValueError("DySample style='pl' requires channels divisible by scale^2")
        if in_channels < groups or in_channels % groups != 0:
            raise ValueError("DySample requires in_channels divisible by groups")

        if style == "pl":
            in_channels = in_channels // scale ** 2
            out_channels = 2 * groups
        else:
            out_channels = 2 * groups * scale ** 2

        self.offset = nn.Conv2d(in_channels, out_channels, 1)
        _normal_init(self.offset, std=0.001)
        if dyscope:
            self.scope = nn.Conv2d(in_channels, out_channels, 1, bias=False)
            _constant_init(self.scope, val=0.0)

        self.register_buffer("init_pos", self._init_pos())

    def _init_pos(self) -> torch.Tensor:
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        return torch.stack(torch.meshgrid([h, h], indexing="ij")).transpose(1, 2).repeat(
            1, self.groups, 1
        ).reshape(1, -1, 1, 1)

    def sample(self, x: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        b, _, h, w = offset.shape
        offset = offset.reshape(b, 2, -1, h, w)
        coords_h = torch.arange(h, device=x.device, dtype=x.dtype) + 0.5
        coords_w = torch.arange(w, device=x.device, dtype=x.dtype) + 0.5
        coords = torch.stack(torch.meshgrid([coords_w, coords_h], indexing="ij")).transpose(1, 2)
        coords = coords.unsqueeze(1).unsqueeze(0)
        normalizer = torch.tensor([w, h], dtype=x.dtype, device=x.device).reshape(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = F.pixel_shuffle(coords.reshape(b, -1, h, w), self.scale).reshape(
            b, 2, -1, self.scale * h, self.scale * w
        ).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        sampled = F.grid_sample(
            x.reshape(b * self.groups, -1, h, w),
            coords,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )
        return sampled.reshape(b, -1, self.scale * h, self.scale * w)

    def forward_lp(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "scope"):
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward_pl(self, x: torch.Tensor) -> torch.Tensor:
        x_ = F.pixel_shuffle(x, self.scale)
        if hasattr(self, "scope"):
            offset = F.pixel_unshuffle(
                self.offset(x_) * self.scope(x_).sigmoid(), self.scale
            ) * 0.5 + self.init_pos
        else:
            offset = F.pixel_unshuffle(self.offset(x_), self.scale) * 0.25 + self.init_pos
        return self.sample(x, offset)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.style == "pl":
            return self.forward_pl(x)
        return self.forward_lp(x)


class UpsampleModule(nn.Module):
    """Upsample wrapper adapted from GLMambaNet12."""

    def __init__(self, channels: int, mode: str = "bilinear") -> None:
        super().__init__()
        self.mode = mode
        if mode == "pixelshuffle":
            self.expand = nn.Conv2d(channels, channels * 4, 1)
            self.ps = nn.PixelShuffle(2)
        elif mode == "dySample":
            self.dysample = DySample(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "nearest":
            return F.interpolate(x, scale_factor=2, mode="nearest")
        if self.mode == "bilinear":
            return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if self.mode == "pixelshuffle":
            return self.ps(self.expand(x))
        if self.mode == "dySample":
            return self.dysample(x)
        return x


class UpsampleOnlyDecoder(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.base_proj = ConvBNAct(in_ch, in_ch)
        self.up_refine_64 = ConvBNAct(in_ch, in_ch)
        self.up_refine_128 = ConvBNAct(in_ch, in_ch)
        self.up_refine_256 = nn.Sequential(
            ConvBNAct(in_ch, out_ch, kernel_size=1, padding=0),
            ConvBNAct(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.base_proj(x)
        for refine in (self.up_refine_64, self.up_refine_128, self.up_refine_256):
            x = refine(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False))
        return x


class ViTMergeDecoder(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, *, upsample_mode: str = "dysample",
        mode: str = "ws_cascade", freeze_unused: bool = True,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.vit_to_s8 = nn.Sequential(
            UpsampleModule(in_ch, mode="dySample" if upsample_mode == "dysample" else "bilinear"),
            ConvBNAct(in_ch, out_ch, kernel_size=1, padding=0),
            ConvBNAct(out_ch, out_ch, kernel_size=3, padding=1),
        ).requires_grad_(not freeze_unused)
        if mode in {"ws_cascade", "ws_cascade_last"}:
            self.ws_cascade = UM2WSCascadeDecoder(
                in_ch, out_ch, upsample_mode=upsample_mode, base_from_last=mode == "ws_cascade_last"
            )
        elif mode in {"up_only", "up_only_last"}:
            self.up_only = UpsampleOnlyDecoder(in_ch, out_ch)
        else:
            raise ValueError(f"unsupported decoder mode: {mode}")
        self.final_refine = nn.Sequential(
            ConvBNAct(out_ch, out_ch, kernel_size=3, padding=1),
            ConvBNAct(out_ch, out_ch, kernel_size=3, padding=1),
        )

    def forward(self, fused: torch.Tensor, layer_maps: list[torch.Tensor]) -> torch.Tensor:
        if self.mode in {"up_only", "up_only_last"}:
            base = layer_maps[-1] if self.mode == "up_only_last" else fused
            return self.final_refine(self.up_only(base))
        return self.final_refine(self.ws_cascade(fused, layer_maps))
