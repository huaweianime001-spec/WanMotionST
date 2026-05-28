# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""PEFT LoRA helpers for spatial / temporal decoupled attention."""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from peft import LoraConfig, inject_adapter_in_model
except ImportError as e:
    raise ImportError("Install peft: pip install peft>=0.13.0") from e


SPATIAL_LORA_TARGETS = (
    "self_attn.q_spatial,self_attn.k_spatial,self_attn.v_spatial"
)
TEMPORAL_LORA_TARGETS = "q,k,v,o,ffn.0,ffn.2"
SPATIAL_LORA_ADAPTER = "spatial_lora"
TEMPORAL_LORA_ADAPTER = "temporal_lora"


def inject_spatial_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: int = 16,
    pretrained_path: str | None = None,
) -> nn.Module:
    cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights=True,
        target_modules=SPATIAL_LORA_TARGETS.split(","),
    )
    model = inject_adapter_in_model(cfg, model, adapter_name=SPATIAL_LORA_ADAPTER)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.to(torch.float32)
    if pretrained_path:
        load_lora_checkpoint(model, pretrained_path)
    return model


def inject_temporal_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: int = 16,
    spatial_lora_path: str | None = None,
    freeze_spatial: bool = True,
) -> nn.Module:
    """Add temporal LoRA on full q/k/v; optionally load frozen spatial LoRA first."""
    if spatial_lora_path:
        spatial_cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            init_lora_weights=True,
            target_modules=SPATIAL_LORA_TARGETS.split(","),
        )
        model = inject_adapter_in_model(
            spatial_cfg, model, adapter_name=SPATIAL_LORA_ADAPTER)
        load_lora_checkpoint(model, spatial_lora_path)
        if freeze_spatial:
            for name, p in model.named_parameters():
                if SPATIAL_LORA_ADAPTER in name:
                    p.requires_grad_(False)

    temp_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights=True,
        target_modules=TEMPORAL_LORA_TARGETS.split(","),
    )
    model = inject_adapter_in_model(
        temp_cfg, model, adapter_name=TEMPORAL_LORA_ADAPTER)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.to(torch.float32)
    return model


def load_lora_checkpoint(model: nn.Module, path: str) -> None:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(
        f"Loaded LoRA from {path}: "
        f"{len(state) - len(missing)} keys updated, {len(unexpected)} unexpected"
    )


def save_trainable_lora(model: nn.Module, path: str) -> None:
    trainable = {
        n: p.cpu()
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    torch.save(trainable, path)
    print(f"Saved {len(trainable)} LoRA tensors to {path}")


def set_lora_trainable(model: nn.Module, spatial: bool, temporal: bool) -> list[nn.Parameter]:
    for n, p in model.named_parameters():
        p.requires_grad_(False)
        if spatial and SPATIAL_LORA_ADAPTER in n:
            p.requires_grad_(True)
        if temporal and TEMPORAL_LORA_ADAPTER in n:
            p.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]
