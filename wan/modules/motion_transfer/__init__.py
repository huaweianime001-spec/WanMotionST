"""CLIP-based motion transfer for Wan TI2V."""
from .clip_encoder import MotionClipEncoder
from .adapter import MotionContextAdapter
from .model import WanModelWithMotion, wrap_wan_model
from .decoupled_model import build_motion_decoupled_model

__all__ = [
    "MotionClipEncoder",
    "MotionContextAdapter",
    "WanModelWithMotion",
    "wrap_wan_model",
    "build_motion_decoupled_model",
]
