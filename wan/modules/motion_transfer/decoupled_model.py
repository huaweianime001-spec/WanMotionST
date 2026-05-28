# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Wan + CLIP motion + spatial-temporal decoupled self-attention."""
from __future__ import annotations

import torch

from ..decoupled_attention import apply_decoupled_self_attention
from ..lora_utils import inject_spatial_lora, inject_temporal_lora, load_lora_checkpoint
from ..model import WanModel
from .model import WanModelWithMotion, wrap_wan_model


def build_motion_decoupled_model(
    wan_model: WanModel,
    heads_pos: list[int] | None = None,
    heads_pos_path: str | None = None,
    spatial_lora_path: str | None = None,
    temporal_lora_path: str | None = None,
    motion_context_len: int = 32,
    motion_dim: int = 512,
    lora_rank: int = 16,
    lora_alpha: int = 16,
) -> WanModelWithMotion:
    """Wrap Wan with motion adapter, split attention heads, optionally load LoRAs."""
    if heads_pos_path:
        data = torch.load(heads_pos_path, map_location="cpu", weights_only=True)
        heads_pos = data.get("heads_pos", data)
        if isinstance(heads_pos, torch.Tensor):
            heads_pos = heads_pos.tolist()

    model = wrap_wan_model(wan_model, motion_context_len, motion_dim)
    model.heads_pos = apply_decoupled_self_attention(model, heads_pos)

    if spatial_lora_path and temporal_lora_path:
        inject_temporal_lora(
            model,
            rank=lora_rank,
            alpha=lora_alpha,
            spatial_lora_path=spatial_lora_path,
            freeze_spatial=True,
        )
        load_lora_checkpoint(model, temporal_lora_path)
    elif spatial_lora_path:
        inject_spatial_lora(
            model, rank=lora_rank, alpha=lora_alpha, pretrained_path=spatial_lora_path)
    elif temporal_lora_path:
        inject_temporal_lora(
            model,
            rank=lora_rank,
            alpha=lora_alpha,
            spatial_lora_path=None,
            freeze_spatial=False,
        )
        load_lora_checkpoint(model, temporal_lora_path)

    return model
