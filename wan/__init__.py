# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Wan video generation package. Heavy submodules are lazy-loaded on attribute access."""
from . import configs, distributed

__all__ = [
    "configs",
    "distributed",
    "WanT2V",
    "WanI2V",
    "WanTI2V",
    "WanTI2VMotion",
    "WanS2V",
    "WanAnimate",
]


def __getattr__(name):
    if name == "WanT2V":
        from .text2video import WanT2V
        return WanT2V
    if name == "WanI2V":
        from .image2video import WanI2V
        return WanI2V
    if name == "WanTI2V":
        from .textimage2video import WanTI2V
        return WanTI2V
    if name == "WanTI2VMotion":
        from .textimage2video_motion import WanTI2VMotion
        return WanTI2VMotion
    if name == "WanS2V":
        from .speech2video import WanS2V
        return WanS2V
    if name == "WanAnimate":
        from .animate import WanAnimate
        return WanAnimate
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
