# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Spatial-temporal decoupled self-attention (FollowYourMotion-style head split)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..head_classifier import default_heads_pos
from .attention import flash_attention
from .model import WanSelfAttention, rope_apply


class WanDecoupledSelfAttention(WanSelfAttention):
    """Self-attention with Q/K/V split into temporal and spatial head groups.

    heads_pos: list[int] per head — 0 = temporal, 1 = spatial.
    After split_qkv(), original q/k/v Linear layers are removed and replaced by
    q_temporal, q_spatial, etc. LoRA can target the *_temporal / *_spatial modules.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.heads_pos: list[int] | None = None
        self._split_done = False

    def split_qkv(self, heads_pos: list[int]) -> None:
        if self._split_done:
            return
        assert len(heads_pos) == self.num_heads
        self.heads_pos = list(heads_pos)
        head_dim = self.head_dim

        wq = self.q.weight.data
        wk = self.k.weight.data
        wv = self.v.weight.data

        q_temp, q_spa, k_temp, k_spa, v_temp, v_spa = [], [], [], [], [], []
        for i, t in enumerate(self.heads_pos):
            cq, ck, cv = (
                wq[i * head_dim:(i + 1) * head_dim],
                wk[i * head_dim:(i + 1) * head_dim],
                wv[i * head_dim:(i + 1) * head_dim],
            )
            if t == 0:
                q_temp.append(cq)
                k_temp.append(ck)
                v_temp.append(cv)
            else:
                q_spa.append(cq)
                k_spa.append(ck)
                v_spa.append(cv)

        in_dim = wq.shape[1]
        device, dtype = wq.device, wq.dtype

        self.q_temporal = nn.Linear(in_dim, len(q_temp) * head_dim, bias=False)
        self.q_spatial = nn.Linear(in_dim, len(q_spa) * head_dim, bias=False)
        self.k_temporal = nn.Linear(in_dim, len(k_temp) * head_dim, bias=False)
        self.k_spatial = nn.Linear(in_dim, len(k_spa) * head_dim, bias=False)
        self.v_temporal = nn.Linear(in_dim, len(v_temp) * head_dim, bias=False)
        self.v_spatial = nn.Linear(in_dim, len(v_spa) * head_dim, bias=False)

        self.q_temporal.weight.data = torch.cat(q_temp, dim=0).to(device=device, dtype=dtype)
        self.q_spatial.weight.data = torch.cat(q_spa, dim=0).to(device=device, dtype=dtype)
        self.k_temporal.weight.data = torch.cat(k_temp, dim=0).to(device=device, dtype=dtype)
        self.k_spatial.weight.data = torch.cat(k_spa, dim=0).to(device=device, dtype=dtype)
        self.v_temporal.weight.data = torch.cat(v_temp, dim=0).to(device=device, dtype=dtype)
        self.v_spatial.weight.data = torch.cat(v_spa, dim=0).to(device=device, dtype=dtype)

        del self.q, self.k, self.v
        self._split_done = True

    def mix_heads(self, temporal: torch.Tensor, spatial: torch.Tensor) -> torch.Tensor:
        assert self.heads_pos is not None
        head_dim = self.head_dim
        out = []
        ind_t = ind_s = 0
        for t in self.heads_pos:
            if t == 0:
                out.append(temporal[:, :, ind_t * head_dim:(ind_t + 1) * head_dim])
                ind_t += 1
            else:
                out.append(spatial[:, :, ind_s * head_dim:(ind_s + 1) * head_dim])
                ind_s += 1
        return torch.cat(out, dim=-1)

    def forward(self, x, seq_lens, grid_sizes, freqs):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        if not self._split_done:
            return super().forward(x, seq_lens, grid_sizes, freqs)

        q = self.norm_q(self.mix_heads(self.q_temporal(x), self.q_spatial(x)))
        k = self.norm_k(self.mix_heads(self.k_temporal(x), self.k_spatial(x)))
        v = self.mix_heads(self.v_temporal(x), self.v_spatial(x))

        q = q.view(b, s, n, d)
        k = k.view(b, s, n, d)
        v = v.view(b, s, n, d)

        out = flash_attention(
            q=rope_apply(q, grid_sizes, freqs),
            k=rope_apply(k, grid_sizes, freqs),
            v=v,
            k_lens=seq_lens,
            window_size=self.window_size,
        )
        out = out.flatten(2)
        return self.o(out)


def apply_decoupled_self_attention(
    model: nn.Module,
    heads_pos: list[int] | None = None,
) -> list[int]:
    """Replace each block's self_attn with WanDecoupledSelfAttention and split QKV."""
    num_heads = model.blocks[0].num_heads
    if heads_pos is None:
        heads_pos = default_heads_pos(num_heads)

    for block in model.blocks:
        old = block.self_attn
        dec = WanDecoupledSelfAttention(
            old.dim,
            old.num_heads,
            window_size=old.window_size,
            qk_norm=old.qk_norm,
            eps=old.eps,
        )
        dec.load_state_dict(old.state_dict(), strict=False)
        dec.to(next(old.parameters()).device, dtype=next(old.parameters()).dtype)
        dec.split_qkv(heads_pos)
        block.self_attn = dec

    model.heads_pos = heads_pos
    return heads_pos
