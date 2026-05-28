#!/usr/bin/env python3
"""Train CLIP motion adapter on decoupled Wan (optionally with frozen spatial/temporal LoRA)."""
import argparse
import logging
import os
import sys

# Re-use the existing motion training loop; decoupled heads are applied at inference.
from train_motion import main as train_motion_main

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        stream=sys.stdout,
    )
    logging.info(
        "train_motion_st delegates to train_motion.py for CLIP motion adapter training. "
        "Run train_spatial_lora.py and train_temporal_lora.py for ST-LoRA, then "
        "generate_motion_st.py with all checkpoints."
    )
    train_motion_main()
