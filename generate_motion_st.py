#!/usr/bin/env python3
"""Motion transfer inference: CLIP driver motion + decoupled ST-LoRA + Wan TI2V/T2V."""
import argparse
import logging
import os
import random
import sys
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

import torch
from PIL import Image

from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
from wan.textimage2video_motion_st import WanTI2VMotionST
from wan.utils.utils import save_video, str2bool


def parse_args():
    p = argparse.ArgumentParser(
        description="Wan motion transfer with spatial-temporal decoupled LoRA")
    p.add_argument("--task", default="ti2v-5B", choices=["ti2v-5B", "t2v-1.3B"])
    p.add_argument("--ckpt_dir", required=True)
    p.add_argument("--image", required=True, help="Target appearance image")
    p.add_argument("--motion_video", required=True, help="Driver video for motion")
    p.add_argument("--prompt", required=True)
    p.add_argument("--motion_ckpt", default=None, help="CLIP motion adapter checkpoint")
    p.add_argument("--heads_pos", default="checkpoints/heads_pos.pt")
    p.add_argument("--spatial_lora", default=None)
    p.add_argument("--temporal_lora", default=None)
    p.add_argument("--motion_ref_image", default=None)
    p.add_argument("--motion_cache", default=None)
    p.add_argument("--size", default=None)
    p.add_argument("--frame_num", type=int, default=None)
    p.add_argument("--sample_steps", type=int, default=None)
    p.add_argument("--sample_shift", type=float, default=None)
    p.add_argument("--sample_guide_scale", type=float, default=None)
    p.add_argument("--sample_solver", default="unipc")
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--keep_gpu", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--offload_model", default=None, type=str2bool)
    p.add_argument("--t5_cpu", action="store_true")
    p.add_argument("--convert_model_dtype", action="store_true")
    p.add_argument("--base_seed", type=int, default=-1)
    p.add_argument("--save_file", default=None)
    p.add_argument("--device", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        stream=sys.stdout,
    )

    cfg = WAN_CONFIGS[args.task]
    if args.fast:
        args.keep_gpu = True
        args.size = args.size or ("832*480" if args.task == "ti2v-5B" else "832*480")
        args.frame_num = args.frame_num or 49
        args.sample_steps = args.sample_steps or 40

    if args.task == "ti2v-5B" and args.size is None:
        args.size = "1280*704"
    if args.task == "t2v-1.3B" and args.size is None:
        args.size = "832*480"

    frame_num = args.frame_num or getattr(cfg, "frame_num", 81)
    sampling_steps = args.sample_steps or cfg.sample_steps
    shift = args.sample_shift or cfg.sample_shift
    guide_scale = args.sample_guide_scale or cfg.sample_guide_scale
    offload = args.offload_model
    if offload is None:
        offload = not args.keep_gpu

    pipe = WanTI2VMotionST(
        config=cfg,
        checkpoint_dir=args.ckpt_dir,
        motion_ckpt_path=args.motion_ckpt,
        heads_pos_path=args.heads_pos if os.path.isfile(args.heads_pos) else None,
        spatial_lora_path=args.spatial_lora,
        temporal_lora_path=args.temporal_lora,
        lora_rank=args.lora_rank,
        device_id=args.device,
        t5_cpu=args.t5_cpu,
        convert_model_dtype=args.convert_model_dtype,
        init_on_cpu=not args.keep_gpu,
    )

    img = Image.open(args.image).convert("RGB")
    motion_ref = Image.open(args.motion_ref_image or args.image).convert("RGB")

    if args.motion_cache and os.path.isfile(args.motion_cache):
        motion_context = torch.load(args.motion_cache, map_location="cpu", weights_only=True)
        if isinstance(motion_context, dict):
            motion_context = motion_context.get("motion_context", motion_context)
        motion_context = motion_context.to(pipe.device)
    else:
        motion_context = pipe.encode_motion(
            args.motion_video,
            motion_ref,
            frame_num,
            max_area=MAX_AREA_CONFIGS[args.size],
        )
        if args.motion_cache:
            os.makedirs(os.path.dirname(args.motion_cache) or ".", exist_ok=True)
            torch.save({"motion_context": motion_context.cpu()}, args.motion_cache)

    seed = args.base_seed if args.base_seed >= 0 else random.randint(0, sys.maxsize)
    video = pipe.i2v(
        input_prompt=args.prompt,
        img=img,
        max_area=MAX_AREA_CONFIGS[args.size],
        frame_num=frame_num,
        shift=shift,
        sample_solver=args.sample_solver,
        sampling_steps=sampling_steps,
        guide_scale=guide_scale,
        seed=seed,
        offload_model=offload,
        motion_context=motion_context,
        ref_image_for_motion=motion_ref,
        motion_max_area=MAX_AREA_CONFIGS[args.size],
    )

    out = args.save_file or f"motion_st_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    save_video(
        tensor=video[None],
        save_file=out,
        fps=cfg.sample_fps,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )
    logging.info("Saved %s", out)


if __name__ == "__main__":
    main()
