#!/usr/bin/env python3
"""detectron2 Backbone: DINOv3 ViT-B/16 + dinov3's official DINOv3_Adapter.

The default is frozen feature extraction. ``DINOV3_TRAIN_BACKBONE=1`` opts
into end-to-end ViT fine-tuning; block activation checkpointing can be enabled
with ``DINOV3_BACKBONE_GRAD_CHECKPOINTING=on``.

Interleaving finding (from reading dinov3_adapter.py): the adapter does NOT
interleave its interaction blocks with backbone blocks — it makes ONE call
``backbone.get_intermediate_layers(x, n=interaction_indexes,
return_class_token=True)`` (+ bf16 cuda autocast). In the default frozen mode
that call runs under ``torch.no_grad()`` as in Meta's code. Full-finetune
mode keeps the architecture but allows gradients through the ViT trunk.

What the adapter expects back (per dinov3's own
``DinoVisionTransformer.get_intermediate_layers``): a list of
``(x_norm_patchtokens, x_norm_clstoken)`` — final-norm applied, prefix
tokens stripped from the patch stream. ``_SegTimmDinoV3`` below adds that
calling convention on top of TimmDinoV3Backbone WITHOUT modifying
meta_baseline/backbone_adapter.py (the block loop is replicated here).

Emits detectron2 features: res2 (stride 4), res3 (8), res4 (16), res5
(32), all embed_dim channels — what the Mask2Former MSDeformAttn pixel
decoder consumes. Requires H, W divisible by 32 (adapter's DWConv splits
tokens 16/4/1 across strides 8/16/32) -> size_divisibility = 32.

Adapter hyperparameters follow dinov3's own segmentation stack for
ViT-B/16: interaction_indexes = FOUR_EVEN_INTERVALS of 12 blocks =
[2, 5, 8, 11] (dinov3/eval/segmentation/models/__init__.py), everything
else at DINOv3_Adapter defaults (deform_num_heads 16, n_points 4,
drop_path_rate 0.3, cffn_ratio 0.25, deform_ratio 0.5, with_cp True).

detectron2 is imported guarded: the pure-torch core
(``FrozenDINOv3AdapterCore``) is testable without detectron2; the
BACKBONE_REGISTRY registration only happens when detectron2 is present.

dinov3's MSDeformAttn runs a pure-PyTorch grid_sample forward and only
needs the compiled ``MultiScaleDeformableAttention`` extension for
BACKWARD. On the remote, Mask2Former's compiled op satisfies the import;
locally it is absent, so we swap in an autograd-transparent fallback
(grid_sample backward is differentiable) — slower, same math.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

INST_SEG = Path(__file__).resolve().parent
DINO_DET = INST_SEG.parent
sys.path.insert(0, os.environ.get("DINOV3_REPO", "third_party/dinov3"))
sys.path.insert(0, str(INST_SEG))

# torch < 2.4 lacks torch.amp.custom_fwd/custom_bwd, which dinov3's
# ms_deform_attn.py imports at module load. Shim them onto the cuda-amp
# equivalents (device_type is always "cuda" in dinov3's usage) so
# third_party/dinov3 stays byte-identical upstream.
if not hasattr(torch.amp, "custom_fwd"):  # torch < 2.4
    import torch.cuda.amp as _cuda_amp

    def _shim(name):
        fn = getattr(_cuda_amp, name)

        def wrapper(*dargs, **dkwargs):
            dkwargs.pop("device_type", None)   # always "cuda" in dinov3
            if dargs:                          # bare decorator form
                return fn(*dargs, **dkwargs)
            if dkwargs:                        # e.g. custom_fwd(cast_inputs=...)
                return fn(**dkwargs)
            return fn                          # e.g. custom_bwd(device_type=...)

        return wrapper

    torch.amp.custom_fwd = _shim("custom_fwd")
    torch.amp.custom_bwd = _shim("custom_bwd")

from dinov3.eval.segmentation.models.backbone.dinov3_adapter import (  # noqa: E402
    DINOv3_Adapter,
)
from dinov3.eval.segmentation.models.backbone import dinov3_adapter as _adapter_module
from checkpoint_compat import configure_adapter_checkpointing

configure_adapter_checkpointing(_adapter_module)
from dinov3.eval.segmentation.models.utils import ms_deform_attn as _msda  # noqa: E402

from backbone_adapter import BACKBONE_WEIGHTS, TimmDinoV3Backbone  # noqa: E402

if _msda.MSDA is None:
    class _TorchMSDeformAttnFn:
        """Autograd-transparent stand-in when the compiled op is absent."""

        @staticmethod
        def apply(value, value_spatial_shapes, value_level_start_index,
                  sampling_locations, attention_weights, im2col_step):
            return _msda.ms_deform_attn_core_pytorch(
                value, value_spatial_shapes, sampling_locations, attention_weights)

    _msda.MSDeformAttnFunction = _TorchMSDeformAttnFn

try:
    from detectron2.modeling import BACKBONE_REGISTRY, Backbone, ShapeSpec
except ImportError:                     # local dev box: no detectron2
    BACKBONE_REGISTRY = None


class _SegTimmDinoV3(TimmDinoV3Backbone):
    """TimmDinoV3Backbone + dinov3's get_intermediate_layers calling convention.

    Replicates the parent's block loop (unchanged semantics: final norm on
    every tapped block output) but returns ``(patch_tokens, cls_token)``
    with prefix tokens stripped, optionally reshaped — matching
    dinov3's DinoVisionTransformer.get_intermediate_layers(norm=True).
    """

    def __init__(self, weights: str = BACKBONE_WEIGHTS, *, trainable: bool = False,
                 gradient_checkpointing: bool = False):
        super().__init__(weights)
        self.trainable = bool(trainable)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.vit.requires_grad_(self.trainable)

    def train(self, mode: bool = True):
        # TimmDinoV3Backbone intentionally keeps its trunk in eval mode for
        # frozen feature extraction. In full-finetune mode, propagate train()
        # normally so stochastic depth follows standard training behavior.
        nn.Module.train(self, mode)
        if not self.trainable:
            self.vit.eval()
        return self

    def get_intermediate_layers(self, x: torch.Tensor, n, reshape: bool = False,
                                return_class_token: bool = False):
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
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                # Bind the current block and rotary embeddings for backward
                # recomputation; use_reentrant=False supports image inputs
                # that do not themselves require gradients.
                h = checkpoint(
                    lambda tokens, block=blk, rotary=rot: block(tokens, rope=rotary),
                    h, use_reentrant=False)
            else:
                h = blk(h, rope=rot)
            if i in pick:
                outs.append(h)
        assert len(outs) == len(layers), (len(outs), layers)
        res = []
        for o in outs:
            o = v.norm(o)                         # final norm, as dinov3 does
            cls = o[:, 0]
            patch = o[:, v.num_prefix_tokens:]
            if reshape:
                patch = (patch.reshape(B, H, W, C)
                         .permute(0, 3, 1, 2).contiguous())
            res.append((patch, cls) if return_class_token else patch)
        return res


class FrozenDINOv3AdapterCore(nn.Module):
    """DINOv3 ViT-B/16 + DINOv3_Adapter -> res2..res5 maps.

    Frozen behavior remains the default. In full-finetune mode, the ViT stays
    trainable and receives gradients through the adapter's intermediate taps.
    """

    OUT_STRIDES = {"res2": 4, "res3": 8, "res4": 16, "res5": 32}

    def __init__(self, weights: str = BACKBONE_WEIGHTS,
                 interaction_indexes=(2, 5, 8, 11), *,
                 train_backbone: bool = False,
                 backbone_gradient_checkpointing: bool = False,
                 **adapter_kwargs):
        super().__init__()
        self.train_backbone = bool(train_backbone)
        self.vit_backbone = _SegTimmDinoV3(
            weights, trainable=self.train_backbone,
            gradient_checkpointing=backbone_gradient_checkpointing)
        self.adapter = DINOv3_Adapter(
            self.vit_backbone,
            interaction_indexes=list(interaction_indexes),
            freeze_backbone=not self.train_backbone, **adapter_kwargs)
        if not self.train_backbone:
            for p in self.vit_backbone.parameters():
                assert not p.requires_grad
        elif not any(p.requires_grad for p in self.vit_backbone.parameters()):
            raise RuntimeError("DINOv3 full-finetune requested but no ViT parameters are trainable")

    @property
    def embed_dim(self) -> int:
        return self.vit_backbone.embed_dim

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.train_backbone:
            self.vit_backbone.eval()      # frozen feature extractor stays eval
        return self

    def forward(self, x: torch.Tensor) -> dict:
        feats = self.adapter(x)           # {"1": s4, "2": s8, "3": s16, "4": s32}
        return {"res2": feats["1"], "res3": feats["2"],
                "res4": feats["3"], "res5": feats["4"]}


if BACKBONE_REGISTRY is not None:

    @BACKBONE_REGISTRY.register()
    class FrozenDINOv3Adapter(Backbone):
        """detectron2 wrapper around FrozenDINOv3AdapterCore.

        Weights path: ``DINOV3_WEIGHTS`` env var, defaulting to the local
        staged safetensors (train_inst.py --backbone-weights sets it).
        """

        def __init__(self, cfg, input_shape):
            super().__init__()
            train_backbone = os.environ.get("DINOV3_TRAIN_BACKBONE", "0") == "1"
            backbone_checkpointing = (
                train_backbone
                and os.environ.get("DINOV3_BACKBONE_GRAD_CHECKPOINTING", "on") == "on")
            self.core = FrozenDINOv3AdapterCore(
                weights=os.environ.get("DINOV3_WEIGHTS", BACKBONE_WEIGHTS),
                with_cp=os.environ.get("DINOV3_ADAPTER_CHECKPOINTING", "on") == "on",
                train_backbone=train_backbone,
                backbone_gradient_checkpointing=backbone_checkpointing)
            self._out_features = ["res2", "res3", "res4", "res5"]
            self._out_feature_channels = {k: self.core.embed_dim
                                          for k in self._out_features}
            self._out_feature_strides = dict(self.core.OUT_STRIDES)
            self._size_divisibility = 32

        def forward(self, x: torch.Tensor) -> dict:
            return self.core(x)

        def output_shape(self):
            return {name: ShapeSpec(channels=self._out_feature_channels[name],
                                    stride=self._out_feature_strides[name])
                    for name in self._out_features}

        @property
        def size_divisibility(self):
            return self._size_divisibility
