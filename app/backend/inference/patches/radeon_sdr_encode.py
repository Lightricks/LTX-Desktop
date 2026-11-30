"""Check native gfx1151 decoder output before packing limited-range H.264 frames."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator

import torch
from ltx_core.color.yuv import FrameConverter
from ltx_pipelines.utils.media_io.types import H264Frames, VideoPayload
from ltx_pipelines.utils.media_io.video_processor import SdrChunkProcessor

logger = logging.getLogger(__name__)
_original_process = SdrChunkProcessor.process


def _process_sdr(processor: SdrChunkProcessor, video: torch.Tensor) -> Iterator[VideoPayload]:
    converter = processor._frame_converter
    if converter is not FrameConverter.YUV420P_BT709:
        yield from _original_process(processor, video)
        return

    for index, frame in enumerate(video.split(1)):
        if processor._video_marker is not None:
            frame = processor._video_marker.embed(frame)
        # Keep peak host memory proportional to one frame, including for 4K jobs.
        # Read back in the decoder's dtype before the float32 CPU colour transform.
        rgb = frame.detach().to(device="cpu", non_blocking=False).float()
        low, high = torch.aminmax(rgb)
        if not math.isfinite(low.item()) or not math.isfinite(high.item()):
            raise ValueError(
                f"Native Radeon video contains NaN or infinity in decoder RGB "
                f"at frame {index + 1} of this segment, before H.264 encoding."
            )
        packed = converter(rgb.movedim(-1, -3))
        if index == 0:
            y_min, y_max = torch.aminmax(packed[:, :rgb.shape[1], :])
            logger.info(
                "Native Radeon H.264 first frame of segment: RGB %.4f..%.4f, "
                "packed BT.709 luma %d..%d (CPU float32)",
                low.item(), high.item(), y_min.item(), y_max.item(),
            )
        yield H264Frames(packed.numpy(), converter.pixel_format.av_format)


def install() -> None:
    SdrChunkProcessor.process = _process_sdr
