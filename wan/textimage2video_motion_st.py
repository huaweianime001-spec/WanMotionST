# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Wan TI2V / T2V pipeline: CLIP motion + spatial-temporal decoupled attention + LoRA."""
from __future__ import annotations

import logging
import os

import torch

from .modules.motion_transfer.clip_encoder import MotionClipEncoder
from .modules.motion_transfer.decoupled_model import build_motion_decoupled_model
from .textimage2video_motion import WanTI2VMotion


class WanTI2VMotionST(WanTI2VMotion):
    """TI2V / T2V-1.3B with CLIP motion, decoupled heads, optional spatial/temporal LoRA."""

    def __init__(
        self,
        config,
        checkpoint_dir,
        motion_ckpt_path: str | None = None,
        heads_pos_path: str | None = None,
        spatial_lora_path: str | None = None,
        temporal_lora_path: str | None = None,
        lora_rank: int = 16,
        lora_alpha: int = 16,
        **kwargs,
    ):
        self._heads_pos_path = heads_pos_path
        self._spatial_lora_path = spatial_lora_path
        self._temporal_lora_path = temporal_lora_path
        self._lora_rank = lora_rank
        self._lora_alpha = lora_alpha
        super().__init__(
            config=config,
            checkpoint_dir=checkpoint_dir,
            motion_ckpt_path=motion_ckpt_path,
            **kwargs,
        )

    def _configure_model(self, model, use_sp, dit_fsdp, shard_fn, convert_model_dtype):
        from .textimage2video import WanTI2V

        model = WanTI2V._configure_model(
            self, model, use_sp, dit_fsdp, shard_fn, convert_model_dtype)
        wrapped = build_motion_decoupled_model(
            model,
            heads_pos_path=self._heads_pos_path,
            spatial_lora_path=self._spatial_lora_path,
            temporal_lora_path=self._temporal_lora_path,
            motion_context_len=self._num_motion_tokens,
            lora_rank=self._lora_rank,
            lora_alpha=self._lora_alpha,
        )
        self.motion_encoder = MotionClipEncoder(
            num_motion_tokens=self._num_motion_tokens,
            hidden_dim=512,
            freeze_clip=not self._train_motion_encoder,
        ).to(self.device)
        if motion_ckpt := self._motion_ckpt_path:
            if os.path.isfile(motion_ckpt):
                state = torch.load(motion_ckpt, map_location="cpu", weights_only=True)
                if "motion_encoder" in state:
                    self.motion_encoder.load_state_dict(
                        state["motion_encoder"], strict=False)
                if "motion_adapter" in state:
                    wrapped.motion_adapter.load_state_dict(
                        state["motion_adapter"], strict=False)
                logging.info("Loaded motion checkpoint from %s", motion_ckpt)
        if not self.init_on_cpu and not dit_fsdp:
            wrapped.to(self.device)
        return wrapped
