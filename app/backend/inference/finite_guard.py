"""Catch non-finite denoiser output before it can turn into a green video."""

from __future__ import annotations

import platform
from collections.abc import Callable
from typing import Any

import torch

from inference.device import uses_gfx1151_shared_memory


class NonFiniteLatentError(RuntimeError):
    def __init__(self, modality: str, step_index: int | None = None) -> None:
        step = "a denoise step" if step_index is None else f"denoise step {step_index + 1}"
        super().__init__(
            f"The {modality} prediction at {step} contained NaN or Inf values. "
            "The output would be corrupt, so the job was stopped."
        )


def raise_if_nonfinite(result: Any, step_index: int | None = None) -> None:
    """Check predictions on MPS and Windows gfx1151, where invalid output can encode successfully."""
    for modality in ("video", "audio"):
        denoised = getattr(getattr(result, modality, None), "denoised", None)
        if not isinstance(denoised, torch.Tensor):
            continue
        if denoised.device.type != "mps" and not uses_gfx1151_shared_memory(platform.system(), denoised.device):
            continue
        if not bool(torch.isfinite(denoised).all()):
            raise NonFiniteLatentError(modality, step_index)


def wrap_denoiser(denoiser: Callable[..., Any]) -> Callable[..., Any]:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        result = denoiser(*args, **kwargs)
        # ltx-pipelines samplers pass the zero-based step as positional argument five.
        step_index = args[4] if len(args) >= 5 else kwargs.get("step_index")
        raise_if_nonfinite(result, step_index)
        return result

    return wrapped
