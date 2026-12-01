"""Frozen DINOv3-B/16 with the original QKV LoRA and four layer taps."""
from __future__ import annotations

import os

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .lora import LoRALinear


class DINOv3MultiLayer(nn.Module):
    out_layers = (2, 5, 8, 11)

    def __init__(
        self, weights_path: str | None = None, grad_checkpointing: bool = True, *,
        model_name: str = "vit_base_patch16_dinov3.lvd1689m",
        out_layers: tuple[int, ...] = (2, 5, 8, 11), rank: int = 8,
    ) -> None:
        super().__init__()
        import timm

        weights_path = weights_path or os.environ.get("DINOV3_WEIGHTS_PATH")
        self.model = timm.create_model(
            model_name, pretrained=not weights_path, num_classes=0
        )
        if weights_path:
            weights_path = os.fspath(weights_path)
            if weights_path.endswith(".safetensors"):
                from safetensors.torch import load_file

                state = load_file(weights_path)
            else:
                state = torch.load(weights_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict({k.removeprefix("model."): v for k, v in state.items()})
        self.model.eval().requires_grad_(False)
        if rank:
            for block in self.model.blocks:
                attention = block.attn
                attention.qkv = LoRALinear(attention.qkv, rank=rank, alpha=rank)
                if hasattr(attention, "qkv_bias_separate"):
                    # The fused linear path would bypass LoRALinear.forward.
                    attention.qkv_bias_separate = True
        self.out_layers = out_layers
        self.grad_checkpointing = grad_checkpointing and rank > 0
        self.embed_dim = self.model.embed_dim
        self.patch_size = self.model.patch_embed.patch_size[0]
        self.num_prefix_tokens = self.model.num_prefix_tokens

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x, rope = self.model._pos_embed(self.model.patch_embed(x))
        x = self.model.norm_pre(x)
        features = []
        for i, block in enumerate(self.model.blocks):
            if self.grad_checkpointing and torch.is_grad_enabled():
                x = checkpoint(block, x, rope=rope, use_reentrant=False)
            else:
                x = block(x, rope=rope)
            if i in self.out_layers:
                features.append(x[:, self.num_prefix_tokens:, :])
        return features
