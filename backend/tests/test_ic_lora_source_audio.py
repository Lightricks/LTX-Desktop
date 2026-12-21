"""IC-LoRA "source" audio: frozen conditioning when the recipe opts in and the track covers the
clip, else the mux path.

``LTXIcLoraPipeline.generate`` runs against a fake upstream pipeline that records its keywords,
and a fake encoder that keeps the segments it gets. The source tracks are real WAV files.
Each test names the bug it catches.
"""

from __future__ import annotations

import wave
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import inference.ic_lora_pipeline.ic_lora_inference as ic_lora_inference
from ltx_core.types import Audio
from ltx_pipelines.ic_lora import _validate_source_audio  # pyright: ignore[reportPrivateUsage]
from ltx_pipelines.chunks.operators import replace_chunks_audio
from ltx_pipelines.utils.helpers import snap_frames_to_grid
from ltx_pipelines.utils.media_io import AudioInput, PlaybackSegment, decode_audio_from_file

from inference.ic_lora_pipeline.ltx_ic_lora_pipeline import LTXIcLoraPipeline
from inference.ic_lora_pipeline.tiled_ic_lora_pipeline import TiledICLoraPipeline

_RATE = 16_000
# The model audio of the fake run. The encoder must get this object when nothing replaces it.
_PIPELINE_AUDIO = Audio(waveform=torch.zeros(2, 10), sampling_rate=_RATE)


def _wav(path: Path, *, seconds: float, channels: int = 1, noise: bool = False) -> str:
    samples = int(seconds * _RATE)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(_RATE)
        if noise:
            pcm = torch.randint(-20_000, 20_000, (samples * channels,), generator=torch.Generator().manual_seed(0))
            wav_file.writeframes(pcm.to(torch.int16).numpy().astype("<i2").tobytes())
        else:
            wav_file.writeframes(b"\x00\x00" * channels * samples)
    return str(path)


class _Upstream:
    """Fake upstream ``TiledICLoraPipeline``: records the keywords of a one-pass run."""

    def __init__(self, *, fail: bool = False) -> None:
        self.calls: list[dict[str, object]] = []
        self.audio_seen: list[Audio] = []
        self.fail = fail

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        self.calls.append(kwargs)
        audio = kwargs.get("audio")
        if isinstance(audio, AudioInput):
            # Decode the file now, as upstream does: a temp file is gone once the run ends.
            duration = snap_frames_to_grid(int(kwargs["num_frames"])) / float(kwargs["frame_rate"])
            self.audio_seen.append(decode_audio_from_file(str(audio.path), torch.device("cpu")))
            source = decode_audio_from_file(str(audio.path), torch.device("cpu"), audio.start_time, duration)
            _validate_source_audio(source, audio=audio, duration=duration)
        if self.fail:
            raise RuntimeError("run failed")
        return SimpleNamespace(
            video=iter([torch.zeros(9, 64, 64, 3)]), audio=_PIPELINE_AUDIO, num_frames=9, tiling_config=None
        )


def _generate(
    monkeypatch,
    tmp_path: Path,
    source_audio_path: str | None,
    *,
    num_frames: int = 9,
    upstream: _Upstream | None = None,
    condition: bool = True,
) -> tuple[dict[str, object], Audio | None]:
    """The upstream keywords of one 24 fps run, and the audio the encoder got."""
    encoded: list[PlaybackSegment] = []
    monkeypatch.setattr(
        "inference.ic_lora_pipeline.ic_lora_inference.encode_segments_output",
        lambda segments, **kwargs: encoded.extend(segments),  # noqa: ARG005
    )
    upstream = upstream or _Upstream()
    pipe = LTXIcLoraPipeline.__new__(LTXIcLoraPipeline)
    pipe.pipeline = upstream  # type: ignore[assignment]
    pipe._stage_2_ic_lora = False  # noqa: SLF001
    pipe._tiling = None  # noqa: SLF001
    pipe._device = torch.device("cpu")  # noqa: SLF001

    pipe.generate(
        prompt="p",
        seed=1,
        height=512,
        width=768,
        num_frames=num_frames,
        frame_rate=24.0,
        images=[],
        video_conditioning=[("ref.mp4", 1.0)],
        output_path=str(tmp_path / "out.mp4"),
        source_audio_path=source_audio_path,
        condition_on_source_audio=condition,
    )

    (kwargs,) = upstream.calls
    return kwargs, encoded[0].audio


def test_short_source_audio_falls_back_to_mux(monkeypatch, tmp_path) -> None:
    # Bug caught: a track shorter than the clip goes to upstream, which raises, and the job fails.
    source = _wav(tmp_path / "short.wav", seconds=0.1)

    kwargs, audio = _generate(monkeypatch, tmp_path, source)

    assert kwargs["audio"] is None
    assert audio is not None and audio is not _PIPELINE_AUDIO
    assert tuple(audio.waveform.shape) == (2, int(0.1 * _RATE))


def test_covering_source_audio_is_conditioned_and_not_muxed_again(monkeypatch, tmp_path) -> None:
    # Bug caught: a conditioned run also goes through the mux path, or upstream refines the source audio.
    source = _wav(tmp_path / "long.wav", seconds=2.0)

    kwargs, audio = _generate(monkeypatch, tmp_path, source)

    assert kwargs["audio"] == AudioInput(path=Path(source))
    assert kwargs["refine_audio"] is False
    assert audio is _PIPELINE_AUDIO


def test_a_recipe_that_does_not_opt_in_muxes_covering_source_audio(monkeypatch, tmp_path) -> None:
    # Bug caught: every "source" recipe feeds the track to the model, not just the ones that opt in.
    source = _wav(tmp_path / "long.wav", seconds=2.0, noise=True)

    kwargs, audio = _generate(monkeypatch, tmp_path, source, condition=False)

    assert kwargs["audio"] is None
    assert kwargs["refine_audio"] is True
    assert audio is not None and audio is not _PIPELINE_AUDIO
    assert audio.waveform.any()


def test_generated_audio_still_refines_on_stage_2(monkeypatch, tmp_path) -> None:
    # Bug caught: ``refine_audio=False`` without source audio freezes the generated audio after stage 1.
    kwargs, audio = _generate(monkeypatch, tmp_path, None)

    assert kwargs["audio"] is None
    assert kwargs["refine_audio"] is True
    assert audio is _PIPELINE_AUDIO


# 17 frames at 24 fps is a 0.708 s clip, 18 audio latent frames (25 per second, rounded).
_CLIP_FRAMES = 17
_CLIP_S = _CLIP_FRAMES / 24


def test_audio_a_few_ms_short_is_padded_and_conditioned(monkeypatch, tmp_path) -> None:
    # Bug caught: a track 30 ms short rounds to one latent frame fewer, and the job drops it to mux.
    source = _wav(tmp_path / "short.wav", seconds=_CLIP_S - 0.030)
    upstream = _Upstream()

    kwargs, audio = _generate(monkeypatch, tmp_path, source, num_frames=_CLIP_FRAMES, upstream=upstream)

    conditioned = kwargs["audio"]
    assert isinstance(conditioned, AudioInput) and conditioned.path != Path(source)
    assert len(upstream.audio_seen) == 1  # upstream decoded it and its check passed
    assert kwargs["refine_audio"] is False
    assert audio is _PIPELINE_AUDIO  # conditioned, not muxed


def test_audio_a_second_short_still_falls_back_to_mux(monkeypatch, tmp_path) -> None:
    # Bug caught: padding a track that is far too short, so most of the clip is silent.
    source = _wav(tmp_path / "short.wav", seconds=0.375)

    kwargs, audio = _generate(monkeypatch, tmp_path, source, num_frames=33)  # 1.375 s clip

    assert kwargs["audio"] is None
    assert audio is not None and audio is not _PIPELINE_AUDIO


def test_audio_just_over_one_latent_frame_short_falls_back_to_mux(monkeypatch, tmp_path) -> None:
    # Bug caught: the pad limit is off, so 45 ms short (more than one 40 ms frame) is padded.
    source = _wav(tmp_path / "short.wav", seconds=_CLIP_S - 0.045)

    kwargs, audio = _generate(monkeypatch, tmp_path, source, num_frames=_CLIP_FRAMES)

    assert kwargs["audio"] is None
    assert audio is not None and audio is not _PIPELINE_AUDIO


def test_covering_audio_is_used_as_is_without_a_temp_file(monkeypatch, tmp_path) -> None:
    # Bug caught: a track that already covers the clip is copied to a temp file on every run.
    writes: list[Path] = []
    monkeypatch.setattr(ic_lora_inference, "_write_padded_wav", lambda _source, path, **_kw: writes.append(path))
    source = _wav(tmp_path / "exact.wav", seconds=_CLIP_S)

    kwargs, _audio = _generate(monkeypatch, tmp_path, source, num_frames=_CLIP_FRAMES)

    assert kwargs["audio"] == AudioInput(path=Path(source))
    assert writes == []


def test_padded_track_keeps_the_source_samples_and_adds_silence(monkeypatch, tmp_path) -> None:
    # Bug caught: padding rescales, shifts or requantizes the source, or pads with noise.
    source = _wav(tmp_path / "short.wav", seconds=_CLIP_S - 0.030, noise=True)
    upstream = _Upstream()

    _generate(monkeypatch, tmp_path, source, num_frames=_CLIP_FRAMES, upstream=upstream)

    original = decode_audio_from_file(source, torch.device("cpu"))
    (padded,) = upstream.audio_seen
    assert original is not None and padded is not None
    head = original.waveform.shape[-1]
    assert padded.sampling_rate == original.sampling_rate
    assert torch.equal(padded.waveform[..., :head], original.waveform)
    tail = padded.waveform[..., head:]
    assert tail.shape[-1] > 0 and not tail.any()
    assert padded.waveform.shape[-1] / padded.sampling_rate >= _CLIP_S


@pytest.mark.parametrize("fail", [False, True])
def test_padded_temp_file_is_removed_after_the_run(monkeypatch, tmp_path, fail: bool) -> None:
    # Bug caught: each padded run leaves a WAV behind in the temp folder, or one that failed does.
    source = _wav(tmp_path / "short.wav", seconds=_CLIP_S - 0.030)
    upstream = _Upstream(fail=fail)

    if fail:
        with pytest.raises(RuntimeError, match="run failed"):
            _generate(monkeypatch, tmp_path, source, num_frames=_CLIP_FRAMES, upstream=upstream)
    else:
        _generate(monkeypatch, tmp_path, source, num_frames=_CLIP_FRAMES, upstream=upstream)

    (call,) = upstream.calls
    padded = call["audio"]
    assert isinstance(padded, AudioInput) and padded.path != Path(source)
    assert not padded.path.exists()
    assert not padded.path.parent.exists()


@pytest.mark.parametrize("channels", [1, 6])
def test_mono_source_audio_is_made_stereo_before_encode(tmp_path, channels: int) -> None:
    # Bug caught: a mono (or 5.1) track reaches the stereo-only audio VAE and the run crashes.
    source = _wav(tmp_path / "track.wav", seconds=1.0, channels=channels)
    pipe = TiledICLoraPipeline.__new__(TiledICLoraPipeline)
    pipe.device = torch.device("cpu")

    decoded = pipe._decode_source_audio(AudioInput(path=Path(source)), duration=0.5)  # noqa: SLF001

    assert tuple(decoded.waveform.shape[:2]) == (1, 2)


def test_padded_wav_keeps_the_sign_of_full_scale_samples(tmp_path) -> None:
    # Bug caught: float32 rounds the int32 ceiling up to 2**31, so +1.0 (and a clipped +1.01)
    # wraps to -2**31 in the 32-bit WAV and clicks.
    samples = [1.0, 1.01, -1.0, -1.01, 0.5, 0.0]
    source = Audio(waveform=torch.tensor([samples, samples[::-1]], dtype=torch.float32), sampling_rate=_RATE)
    path = tmp_path / "full-scale.wav"

    ic_lora_inference._write_padded_wav(source, path, seconds=len(samples) / _RATE)  # noqa: SLF001

    with wave.open(str(path), "rb") as wav_file:
        assert wav_file.getsampwidth() == 4
        frames = wav_file.readframes(wav_file.getnframes())
    pcm = torch.frombuffer(bytearray(frames), dtype=torch.int32).reshape(-1, 2).T.tolist()
    top, bottom = 2**31 - 1, -(2**31)
    assert pcm[0] == [top, top, bottom, bottom, 2**30, 0]
    assert pcm[1] == pcm[0][::-1]
    decoded = decode_audio_from_file(str(path), torch.device("cpu"))
    assert decoded is not None
    left = decoded.waveform.reshape(2, -1)[0, : len(samples)]
    assert torch.equal(torch.sign(left), torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0, 0.0]))


class _NtscUpstream(_Upstream):
    """A one-pass run whose output carries the source track the way upstream does when it is frozen."""

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        super().__call__(**kwargs)
        num_frames = int(kwargs["num_frames"])
        frame_rate = float(kwargs["frame_rate"])
        (segment,) = [PlaybackSegment(video=torch.zeros(num_frames, 64, 64, 3), audio=None)]
        audio = kwargs.get("audio")
        if isinstance(audio, AudioInput):
            duration = snap_frames_to_grid(num_frames) / frame_rate
            source = decode_audio_from_file(str(audio.path), torch.device("cpu"), audio.start_time, duration)
            assert source is not None
            # As upstream ``_encode_source_audio`` keeps it for the chunks: stereo, batch dim dropped.
            source = Audio(waveform=source.waveform.squeeze(0), sampling_rate=source.sampling_rate)
            (segment,) = replace_chunks_audio(iter([segment]), source, frame_rate)
        # Without conditioning the model audio is a 10-sample stub: the mux path must replace it.
        return SimpleNamespace(
            video=iter([segment.video]),
            audio=segment.audio or _PIPELINE_AUDIO,
            num_frames=num_frames,
            tiling_config=None,
        )


@pytest.mark.parametrize("condition", [True, False], ids=["conditioned", "muxed"])
def test_ntsc_source_audio_ends_with_the_video(tmp_path, condition: bool) -> None:
    # Bug caught: the conditioned track is cut to a different length than the muxed one, or the
    # 29.97 fps video is written at another rate, so audio and video end apart.
    import av

    num_frames, frame_rate = 49, 30000 / 1001
    source = _wav(tmp_path / "ntsc.wav", seconds=3.0, channels=2, noise=True)
    output = tmp_path / "out.mp4"
    upstream = _NtscUpstream()
    pipe = LTXIcLoraPipeline.__new__(LTXIcLoraPipeline)
    pipe.pipeline = upstream  # type: ignore[assignment]
    pipe._stage_2_ic_lora = False  # noqa: SLF001
    pipe._tiling = None  # noqa: SLF001
    pipe._device = torch.device("cpu")  # noqa: SLF001

    pipe.generate(
        prompt="p",
        seed=1,
        height=64,
        width=64,
        num_frames=num_frames,
        frame_rate=frame_rate,
        images=[],
        video_conditioning=[("ref.mp4", 1.0)],
        output_path=str(output),
        source_audio_path=source,
        condition_on_source_audio=condition,
    )

    (kwargs,) = upstream.calls
    assert (kwargs["audio"] is not None) is condition
    with av.open(str(output)) as container:
        video_stream = container.streams.video[0]
        audio_stream = container.streams.audio[0]
        frames = sum(1 for _ in container.decode(video_stream))
        container.seek(0)
        samples = sum(frame.samples for frame in container.decode(audio_stream))
        rate = audio_stream.rate
        written_fps = video_stream.average_rate
    # Upstream limits the rate to a denominator of 1000 (see test_encode_keeps_fractional_frame_rate).
    assert written_fps == Fraction(19001, 634)
    assert frames == num_frames
    video_end = frames / float(written_fps)
    audio_end = samples / rate
    # One video frame (33.4 ms): AAC pads its last frame of 1024 samples (21 ms at 48 kHz).
    tolerance = 1 / frame_rate
    assert abs(audio_end - video_end) <= tolerance, (audio_end, video_end)
