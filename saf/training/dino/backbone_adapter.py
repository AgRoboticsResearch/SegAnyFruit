#!/usr/bin/env python3
"""Adapter: timm Eva DINOv3 ViT-B/16 -> the interface dinov3's DINOBackbone expects.

dinov3's eval/detection backbone calls
``backbone.get_intermediate_layers(x, n=[...], reshape=True)`` and reads
``.patch_size`` / ``.n_blocks`` / ``.embed_dim``. timm's Eva lacks
``get_intermediate_layers``, so we replicate its ``forward_features`` block
loop and collect the requested block outputs, each passed through the final
norm (matching dinov3's own ``get_intermediate_layers(norm=True)``).

Weights load from the staged safetensors (never the network), same file as
the E0 pipeline; the module stays frozen and in eval() forever.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import timm

BACKBONE_WEIGHTS = os.environ.get("DINOV3_WEIGHTS", "weights/dinov3/model.safetensors")


class TimmDinoV3Backbone(nn.Module):
    def __init__(self, weights: str = BACKBONE_WEIGHTS):
        super().__init__()
        if os.path.isfile(weights):
            # Local safetensors file available — load explicitly
            import safetensors.torch
            self.vit = timm.create_model(
                "vit_base_patch16_dinov3", pretrained=False,
                dynamic_img_size=True, num_classes=0)
            sd = safetensors.torch.load_file(weights)
            missing, unexpected = self.vit.load_state_dict(sd, strict=False)
            assert not missing and not unexpected, (missing, unexpected)
        else:
            raise FileNotFoundError(f"Set DINOV3_WEIGHTS to a local backbone checkpoint: {weights}")
        self.vit.eval()
        self.vit.requires_grad_(False)
        self.patch_size = 16
        self.n_blocks = len(self.vit.blocks)
        self.embed_dim = self.vit.embed_dim

    def train(self, mode: bool = True):
        super().train(mode)
        self.vit.eval()
        return self

    def get_intermediate_layers(self, x: torch.Tensor, n, reshape: bool = True):
        layers = list(n) if isinstance(n, (list, tuple)) else list(
            range(self.n_blocks - n, self.n_blocks))
        v = self.vit
        h = v.patch_embed(x)                      # [B, H, W, C] (dynamic size)
        B, H, W, C = h.shape
        h, rot = v._pos_embed(h)                  # [B, N+prefix, C], rope embeds
        h = v.norm_pre(h)
        outs = []
        pick = set(layers)
        for i, blk in enumerate(v.blocks):
            h = blk(h, rope=rot)
            if i in pick:
                outs.append(h)
        assert len(outs) == len(layers), (len(outs), layers)
        res = []
        for o in outs:
            o = v.norm(o)                         # final norm, as dinov3 does
            if reshape:
                o = (o[:, v.num_prefix_tokens:]
                     .reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous())
            res.append(o)
        return res

    def forward(self, x: torch.Tensor):           # last block only, convenience
        return self.get_intermediate_layers(x, n=[self.n_blocks - 1])[-1]
