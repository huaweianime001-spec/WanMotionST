# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Classify Wan self-attention heads as spatial vs temporal (FollowYourMotion)."""
from __future__ import annotations

import math

import torch


def default_heads_pos(num_heads: int, temporal_ratio: float = 0.5) -> list[int]:
    """Fallback when attention maps are unavailable: half temporal, half spatial."""
    n_temporal = max(1, int(num_heads * temporal_ratio))
    return [0] * n_temporal + [1] * (num_heads - n_temporal)


def attention_mask_spatial(num_frame: int, frame_size: int) -> torch.Tensor:
    s = num_frame * frame_size
    mask = torch.zeros((s, s))
    block_size, block_thres = 128, frame_size
    num_block = math.ceil(s / block_size)
    for i in range(num_block):
        for j in range(num_block):
            if abs(i - j) < block_thres // block_size:
                mask[
                    i * block_size:(i + 1) * block_size,
                    j * block_size:(j + 1) * block_size,
                ] = 1
    return mask


def attention_mask_temporal(num_frame: int, frame_size: int) -> torch.Tensor:
    pixel = attention_mask_spatial(num_frame, frame_size)
    return pixel.reshape(frame_size, num_frame, frame_size, num_frame).permute(
        1, 0, 3, 2).reshape(num_frame * frame_size, num_frame * frame_size)


def classify_heads_from_maps(
    attn: torch.Tensor,
    num_frames: int,
    frame_size: int,
    spatial_threshold: float = 1.3,
) -> list[int]:
    """Classify each head from attention maps [B, num_heads, S, S].

    Returns heads_pos: 0=temporal, 1=spatial.
    """
    spatial_m = attention_mask_spatial(num_frames, frame_size)
    temporal_m = attention_mask_temporal(num_frames, frame_size)
    types = []
    for i in range(attn.shape[1]):
        ah = attn[:, i]
        w_s = (ah * spatial_m).sum()
        w_t = (ah * temporal_m).sum()
        types.append(1 if w_t < w_s * spatial_threshold else 0)
    return types


def aggregate_heads_pos(all_types: list[list[int]]) -> list[int]:
    """Majority vote across layers for a stable global heads_pos."""
    if not all_types:
        raise ValueError("empty head types")
    n_heads = len(all_types[0])
    out = []
    for h in range(n_heads):
        votes = [layer[h] for layer in all_types]
        out.append(1 if sum(votes) > len(votes) / 2 else 0)
    return out
