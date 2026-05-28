#!/usr/bin/env python3
"""Build spatial/temporal head assignment for decoupled self-attention.

Uses a default 50/50 split when full attention-map collection is unavailable.
For data-driven labels, run FollowYourMotion's Collect_attn_map.py on your
driver video and pass --heads_pos with the exported JSON, or edit the output .pt.

This script does not require CUDA or flash-attn (no model weights loaded).
"""
import argparse

import torch

from wan.configs import WAN_CONFIGS
from wan.head_classifier import default_heads_pos


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--ckpt_dir",
        default=None,
        help="Wan checkpoint directory (optional; only used with --heads_pos)",
    )
    p.add_argument("--task", default="t2v-1.3B", choices=["t2v-1.3B", "ti2v-5B"])
    p.add_argument("--output", default="checkpoints/heads_pos.pt")
    p.add_argument("--temporal_ratio", type=float, default=0.5)
    p.add_argument(
        "--heads_pos",
        type=str,
        default=None,
        help="Optional comma list of 0/1 per head (0=temporal, 1=spatial)",
    )
    args = p.parse_args()

    if args.heads_pos:
        heads_pos = [int(x.strip()) for x in args.heads_pos.split(",")]
    else:
        cfg = WAN_CONFIGS[args.task]
        heads_pos = default_heads_pos(cfg.num_heads, args.temporal_ratio)

    torch.save(
        {
            "heads_pos": heads_pos,
            "task": args.task,
            "ckpt_dir": args.ckpt_dir,
            "note": "0=temporal, 1=spatial. Refine with FollowYourMotion Collect_attn_map if needed.",
        },
        args.output,
    )
    print(f"Saved heads_pos ({len(heads_pos)} heads) to {args.output}")
    print("heads_pos =", heads_pos)


if __name__ == "__main__":
    main()
