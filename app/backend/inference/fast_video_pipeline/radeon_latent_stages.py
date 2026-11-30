"""Validate native gfx1151 still conditioning and spatial upsampling before denoising."""

from __future__ import annotations

import logging
import platform
from collections.abc import Callable
from copy import copy
from typing import Any, TypeVar

import torch

from inference.device import uses_gfx1151_shared_memory

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


class _InvalidOutput(FloatingPointError):
    pass


class _LatentStage:
    def __init__(self, block: Any, name: str):
        self.block = block
        self.name = name

    def check_input(self, tensor: torch.Tensor) -> None:
        if not torch.isfinite(tensor).all().item():
            raise FloatingPointError(f"Native Radeon {self.name} received a non-finite input.")

    def check_output(self, tensor: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        converted = tensor.to(output_dtype)
        if not torch.isfinite(converted).all().item():
            raise _InvalidOutput(f"Native Radeon {self.name} produced a non-finite latent.")
        return converted

    @torch.autocast(device_type="cuda", enabled=False)  # HIP uses the PyTorch cuda device type.
    def run(self, operation: Callable[[Any], _T]) -> _T:
        try:
            return operation(self.block)
        except _InvalidOutput:
            if self.block._dtype != torch.bfloat16:
                raise
        logger.warning("Native Radeon %s produced a non-finite BF16 latent. Retrying this stage in FP32.", self.name)
        # Both vendor blocks build their weights at _dtype on each invocation.
        # Retry after leaving the first model's lifetime; sharing builders preserves the original checkpoint.
        retry = copy(self.block)
        retry._dtype = torch.float32
        try:
            result = operation(retry)
        except _InvalidOutput as exc:
            raise FloatingPointError(f"Native Radeon {self.name} still produced a non-finite latent in FP32.") from exc
        self.block = retry
        logger.info("Native Radeon %s recovered in FP32.", self.name)
        return result


class _CheckedImageConditioner(_LatentStage):
    def load_conditionings(self, *args: Any, **kwargs: Any) -> Any:
        return self.block.load_conditionings(*args, **kwargs)

    def __call__(self, make_conditionings: Callable[..., _T]) -> _T:
        def run(block: Any) -> _T:
            def checked(encoder: torch.nn.Module) -> _T:
                def encode_image(image: torch.Tensor) -> torch.Tensor:
                    self.check_input(image)
                    latent = encoder(image.to(block._dtype))
                    return self.check_output(latent, image.dtype)

                # The distilled pipeline maps each decoded still through this callable,
                # then attaches its original frame binding and strength to the returned tensor.
                return make_conditionings(encode_image)

            return block(checked)

        return self.run(run)


class _CheckedUpsampler(_LatentStage):
    def __call__(self, latent: torch.Tensor) -> torch.Tensor:
        self.check_input(latent)

        def run(block: Any) -> torch.Tensor:
            upscaled = block(latent.to(block._dtype))
            return self.check_output(upscaled, latent.dtype)

        return self.run(run)


def protect_radeon_latent_stages(pipeline: Any, device: torch.device) -> None:
    if not uses_gfx1151_shared_memory(platform.system(), device):
        return
    pipeline.image_conditioner = _CheckedImageConditioner(pipeline.image_conditioner, "keyframe image encoder")
    pipeline.upsampler = _CheckedUpsampler(pipeline.upsampler, "spatial upsampler")
