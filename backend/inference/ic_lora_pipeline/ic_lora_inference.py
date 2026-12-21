"""Types, chunk planning and the streamed encode for one IC-LoRA run (see ``ltx_ic_lora_pipeline``)."""

from __future__ import annotations

import logging
import tempfile
import wave
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

import torch

from inference.ic_lora_tiling import IC_LORA_CHUNK_CARRY_FRAMES
from inference.audio_channels import stereo_waveform
from inference.fast_video_pipeline.nag_config import NagConfig
from inference.common import encode_segments_output, video_chunks_number
from inference.common import AudioOrNone, PipelineTilingType, TilingConfigType
from inference.types import IcLoraSampler

if TYPE_CHECKING:
    from ltx_core.types import Audio
    from ltx_pipelines.chunks import ChunkConfig, OutOfClipGuideRepeat
    from ltx_pipelines.utils.media_io import AudioInput, PlaybackSegment
    from ltx_pipelines.utils.types import ImageConditioningInput as LtxImageInput
    from ltx_pipelines.utils.types import PipelineOutput

logger = logging.getLogger(__name__)


class PipelineKwargs(TypedDict):
    """Arguments shared by ``pipeline(...)`` and ``pipeline.stream_chunks(...)``."""

    prompt: str
    seed: int
    height: int
    width: int
    num_frames: int
    frame_rate: float
    images: list[LtxImageInput]
    video_conditioning: list[tuple[str, float]]
    tiling_config: PipelineTilingType
    skip_stage_2: bool
    conditioning_attention_mask: torch.Tensor | None
    out_of_clip_guides: OutOfClipGuideRepeat
    nag: NagConfig | None
    sampler: IcLoraSampler
    # Source audio with ``refine_audio=False`` is frozen on every stage, and upstream then
    # attaches the source waveform to each chunk.
    audio: AudioInput | None
    refine_audio: bool


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """What one IC-LoRA run hands to the encoder.

    ``segments`` is the ordered playback stream the encoder consumes. A chunked job streams:
    the iterator runs the windows while the caller reads it, so the caller must encode inside
    the denoising progress scope. ``streams`` lists the generators behind it. Call
    ``close_streams`` when the encode ends, also on failure or cancel, so the reference video
    is released.
    """

    segments: Iterator[PlaybackSegment]
    num_frames: int
    tiling_config: TilingConfigType | None
    streams: tuple[Iterator[object], ...] = ()


def segments_from_output(output: PipelineOutput) -> Iterator[PlaybackSegment]:
    """One-pass ``__call__`` output as playback segments: the complete track rides on the first."""
    from ltx_pipelines.utils.media_io import PlaybackSegment

    for index, video in enumerate(output.video):
        yield PlaybackSegment(video=video, audio=output.audio if index == 0 else None)


def inference_result_from_output(output: PipelineOutput) -> InferenceResult:
    segments = segments_from_output(output)
    return InferenceResult(segments, output.num_frames, output.tiling_config, (segments,))


def replace_segment_audio(segments: Iterator[PlaybackSegment], audio: AudioOrNone) -> Iterator[PlaybackSegment]:
    """Swap the audio of a segment stream for one complete track (or none), carried by the first segment."""
    from ltx_pipelines.utils.media_io import PlaybackSegment

    for index, segment in enumerate(segments):
        yield PlaybackSegment(video=segment.video, audio=audio if index == 0 else None)


def close_streams(result: InferenceResult) -> None:
    """Close the generators of a run. A stream already finished closes cleanly."""
    for stream in result.streams:
        if isinstance(stream, Generator):
            stream.close()


def plan_chunks(
    chunk_pixel_frames: int | None,
    *,
    width: int,
    height: int,
    num_frames: int,
    frame_rate: float,
    carry_frames: int = IC_LORA_CHUNK_CARRY_FRAMES,
) -> tuple[ChunkConfig | None, int]:
    """(chunk config, window count) for the window the job budget chose.

    ``None`` means one pass. The budget decides, so the rule is not run again here.
    ``carry_frames`` is the tail one window pins at the start of the next."""
    if chunk_pixel_frames is None:
        return None, 1
    from ltx_core.types import VideoPixelShape
    from ltx_pipelines.chunks import ChunkConfig
    from ltx_pipelines.chunks.layout import uniform_chunk_layouts

    config = ChunkConfig(
        chunk_pixel_frames=chunk_pixel_frames, next_video_carry_frames=carry_frames
    )
    layouts = uniform_chunk_layouts(
        target_pixel_shape=VideoPixelShape(
            batch=1, frames=num_frames, height=height, width=width, fps=frame_rate
        ),
        config=config,
    )
    return config, len(layouts)


# Upstream counts audio in latent frames, 25 per second, and rounds. A track that ends a few
# milliseconds before the clip can round to one frame fewer and be refused. Less than one
# latent frame short, its tail is padded with silence; more than that keeps the mux path.
_PAD_LIMIT_S = 1 / 25


@contextmanager
def conditioning_audio(path: str, *, num_frames: int, frame_rate: float) -> Iterator[AudioInput | None]:
    """The source track as frozen audio conditioning, or None when it cannot cover the clip.

    Upstream refuses a track that is missing or shorter than the clip, with the same check.
    Such a track keeps the mux path in ``resolve_output_segments``. A track less than one
    audio latent frame short is padded with silence into a temp WAV, which is deleted on exit.
    """
    from ltx_pipelines.ic_lora import _validate_source_audio  # pyright: ignore[reportPrivateUsage]
    from ltx_pipelines.utils.helpers import audio_duration_seconds, snap_frames_to_grid
    from ltx_pipelines.utils.media_io import AudioInput, decode_audio_from_file

    audio = AudioInput(path=Path(path))
    duration = snap_frames_to_grid(num_frames) / frame_rate
    source = decode_audio_from_file(path, torch.device("cpu"), 0.0, duration)
    if source is None:
        yield None
        return
    refusal: ValueError | None = None
    try:
        _validate_source_audio(source, audio=audio, duration=duration)
    except ValueError as exc:
        refusal = exc
    if refusal is None:
        yield audio
        return
    shortfall = duration - audio_duration_seconds(source)
    if shortfall >= _PAD_LIMIT_S:
        logger.info("[ic-lora] source audio muxed, not conditioned: %s", refusal)
        yield None
        return
    with tempfile.TemporaryDirectory(prefix="ltx-ic-lora-audio-", ignore_cleanup_errors=True) as scratch:
        padded = Path(scratch) / "source-audio.wav"
        # One latent frame past the clip: upstream crops to the clip, and padding to exactly
        # the clip could round down again.
        _write_padded_wav(source, padded, seconds=duration + _PAD_LIMIT_S)
        logger.info(
            "[ic-lora] source audio %.0f ms short of the %.2fs clip: tail padded with silence, conditioned",
            shortfall * 1000,
            duration,
        )
        yield AudioInput(path=padded)


def _write_padded_wav(source: Audio, path: Path, *, seconds: float) -> None:
    """Write ``source`` as 32-bit PCM, with silence after it up to ``seconds``."""
    # float64: float32 rounds the ceiling 2**31 - 1 up to 2**31, which wraps to -2**31 in <i4,
    # so a full-scale positive sample would flip sign and click.
    waveform = source.waveform.reshape(-1, source.waveform.shape[-1]).to(torch.float64)
    target = max(waveform.shape[-1], round(seconds * source.sampling_rate))
    padded = torch.nn.functional.pad(waveform, (0, target - waveform.shape[-1]))
    pcm = (padded * 2**31).round().clamp(-(2**31), 2**31 - 1).to(torch.int64)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(pcm.shape[0])
        wav_file.setsampwidth(4)
        wav_file.setframerate(int(source.sampling_rate))
        wav_file.writeframes(pcm.T.contiguous().numpy().astype("<i4").tobytes())


def _load_source_audio(path: str, device: torch.device) -> AudioOrNone:
    from ltx_pipelines.utils.media_io import decode_audio_from_file

    src = decode_audio_from_file(path, device)
    if src is None:
        return None
    # decode_audio_from_file returns (1, channels, samples), but encode_video's writer
    # expects a 2D (channels, samples) tensor with exactly 2 channels. Feeding the 3D
    # tensor flattens it in planar order (LL..RR) and it gets misread as interleaved
    # stereo (LRLR..) -> the audio plays sped up and loops. Drop the batch dim and
    # normalize to stereo.
    waveform = stereo_waveform(src.waveform)
    if waveform.ndim == 3:
        waveform = waveform.squeeze(0)
    return replace(src, waveform=waveform)


def resolve_output_segments(
    result: InferenceResult,
    *,
    mute_audio: bool,
    source_audio_path: str | None,
    num_frames: int,
    frame_rate: float,
    device: torch.device,
) -> Iterator[PlaybackSegment]:
    """Playback segments carrying the audio to encode.

    "off" drops it entirely; "source" muxes the input clip's soundtrack and discards the
    prompt-synthesized model audio; otherwise keep the generated audio.
    """
    if mute_audio:
        return replace_segment_audio(result.segments, None)
    if source_audio_path is None:
        return result.segments
    audio = _load_source_audio(source_audio_path, device)
    if audio is None:
        return replace_segment_audio(result.segments, None)
    v_dur = num_frames / frame_rate
    # Trim the source soundtrack to the generated video's length. A longer
    # source (e.g. an 8s clip rendered to 5s) would otherwise keep playing
    # over a frozen last frame.
    max_samples = int(round(v_dur * audio.sampling_rate))
    if audio.waveform.shape[-1] > max_samples:
        audio = replace(audio, waveform=audio.waveform[..., :max_samples])
    a_dur = audio.waveform.shape[-1] / audio.sampling_rate
    logger.info(
        "[ic-lora] source audio: %dHz %dch %.2fs (video %.2fs)%s",
        audio.sampling_rate, audio.waveform.shape[0], a_dur, v_dur,
        "" if abs(a_dur - v_dur) < 0.1 else "  MISMATCH",
    )
    return replace_segment_audio(result.segments, audio)


def encode_result(
    result: InferenceResult,
    *,
    output_path: str,
    num_frames: int,
    frame_rate: float,
    mute_audio: bool,
    source_audio_path: str | None,
    streamed: bool,
    device: torch.device,
) -> None:
    """Mux the audio and encode the video. The streams close on success, failure and cancel.

    That releases the reference video, which a temp file delete needs on Windows.
    """
    try:
        segments = resolve_output_segments(
            result,
            mute_audio=mute_audio,
            source_audio_path=source_audio_path,
            num_frames=num_frames,
            frame_rate=frame_rate,
            device=device,
        )
        # Not rounded: a 29.97 clip at 30 fps plays 0.1% fast and drifts from the source audio.
        encode_segments_output(
            segments,
            fps=frame_rate,
            output_path=output_path,
            video_chunks_number_value=None if streamed else video_chunks_number(result.num_frames, result.tiling_config),
        )
    finally:
        close_streams(result)
