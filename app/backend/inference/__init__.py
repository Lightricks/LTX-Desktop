"""Headless inference library. Public exports only; no desktop infra."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING


def _configure_default_allocator() -> None:
    # PyTorch reads the first configured alias when initializing its allocator.
    if any(key in os.environ for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")):
        return
    runtime = os.environ.get("LTX_GPU_RUNTIME")
    torch_version = getattr(sys.modules.get("torch"), "version", None)
    if runtime in ("rocm", "api") or os.environ.get("LTX_REQUIRE_ROCM") == "1" or getattr(torch_version, "hip", None):
        return
    if sys.platform == "win32" and runtime != "cuda" and not getattr(torch_version, "cuda", None):
        # A source launch without a selected backend could be using HIP. Leave
        # PyTorch's native default in effect until the host identifies CUDA.
        return
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


_configure_default_allocator()

from inference.types import (
    ExtendMode,
    ImageConditioningInput,
    LTXLocalModelId,
    RetakeMode,
)

if TYPE_CHECKING:
    from inference.fast_video_pipeline.ltx_fast_video_pipeline import LTXFastVideoPipeline as LTXFastVideoPipeline

__all__ = [
    "ExtendMode",
    "ImageConditioningInput",
    "LTXFastVideoPipeline",
    "LTXLocalModelId",
    "RetakeMode",
]


def __getattr__(name: str) -> object:
    # TODO: the Pod image in the next PR imports LTXFastVideoPipeline from this package.
    if name == "LTXFastVideoPipeline":
        from inference.fast_video_pipeline.ltx_fast_video_pipeline import LTXFastVideoPipeline

        return LTXFastVideoPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
