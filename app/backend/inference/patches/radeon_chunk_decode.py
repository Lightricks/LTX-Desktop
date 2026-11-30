"""Recover a native Radeon decode from the existing chunk latent before emitting frames."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any

import torch
from ltx_pipelines.chunks import operators

logger = logging.getLogger(__name__)
_original_decode = operators._decode_chunk_video


class InvalidDecoderOutput(RuntimeError):
    """Decoded RGB pixels were non-finite before H.264 encoding."""


def _finite(tensor: torch.Tensor) -> bool:
    lo, hi = torch.aminmax(tensor)
    return bool(torch.isfinite(torch.stack((lo, hi))).all())


def _checked_decoder(decoder: Callable[..., Iterator[torch.Tensor]]) -> Callable[..., Iterator[torch.Tensor]]:
    def checked(*args: Any, **kwargs: Any) -> Iterator[torch.Tensor]:
        batches = decoder(*args, **kwargs)
        try:
            for pixels in batches:
                if not _finite(pixels):
                    raise InvalidDecoderOutput("Native Radeon VAE produced NaN or infinity in decoded pixels.")
                yield pixels
        finally:
            close = getattr(batches, "close", None)
            if close is not None:
                close()

    return checked


def _decode_chunk_video(
    chunk: Any, video_decoder: Any, tiling_config: Any, generator: torch.Generator | None,
    *, dtype: torch.dtype | None, keyframes: bool,
) -> torch.Tensor | None:
    latent = chunk.video
    if not _finite(latent):
        raise ValueError("Native Radeon video latent contains NaN or infinity on entry to the VAE.")
    checked = _checked_decoder(video_decoder)
    requested_dtype = dtype if dtype is not None else video_decoder._dtype
    if requested_dtype != torch.bfloat16 or generator is None:
        return _original_decode(chunk, checked, tiling_config, generator, dtype=dtype, keyframes=keyframes)

    # A generator belongs to this job. Replay this chunk from the same initial
    # noise without exposing partial frames or repeating either denoising stage.
    state = generator.get_state()
    try:
        return _original_decode(chunk, checked, tiling_config, generator, dtype=dtype, keyframes=keyframes)
    except InvalidDecoderOutput:
        logger.warning("Native Radeon BF16 VAE returned invalid pixels. Retrying this chunk in FP32.")

    generator.set_state(state)
    return _original_decode(chunk, checked, tiling_config, generator, dtype=torch.float32, keyframes=keyframes)


def install() -> None:
    operators._decode_chunk_video = _decode_chunk_video
