from types import SimpleNamespace

import pytest
import torch

from inference.patches import radeon_chunk_decode as patch


def _run(decoder, *, latent=None, generator=None, dtype=torch.bfloat16):
    chunk = SimpleNamespace(video=torch.ones(1) if latent is None else latent)
    return patch._decode_chunk_video(chunk, decoder, None, generator, dtype=dtype, keyframes=False)


def test_replays_whole_chunk_from_same_noise_when_later_batch_is_invalid():
    draws = []
    closed = []
    job_rng = torch.Generator().manual_seed(42)

    def decoder(latent, tiling, generator, *, dtype, device_fn):
        draws.append(torch.rand(1, generator=generator))
        try:
            yield torch.full((1, 2, 2, 3), 0.1 if dtype == torch.bfloat16 else 0.5)
            yield torch.full((1, 2, 2, 3), float("nan") if dtype == torch.bfloat16 else 0.25)
        finally:
            closed.append(dtype)

    frames = _run(decoder, generator=job_rng)
    assert frames.shape == (2, 2, 2, 3)
    assert frames[0].eq(0.5).all() and frames[1].eq(0.25).all()
    assert closed == [torch.bfloat16, torch.float32]
    assert torch.equal(draws[0], draws[1])
    comparison = torch.Generator().manual_seed(42)
    torch.rand(1, generator=comparison)
    assert torch.equal(job_rng.get_state(), comparison.get_state())


def test_clean_uniform_frames_keep_the_first_pass():
    calls = []
    def decoder(latent, tiling, generator, *, dtype, device_fn):
        calls.append(dtype)
        yield torch.zeros((1, 2, 2, 3))

    assert _run(decoder, generator=torch.Generator()).eq(0).all()
    assert calls == [torch.bfloat16]


def test_invalid_latent_is_rejected_before_decode():
    with pytest.raises(ValueError, match="on entry"):
        _run(None, latent=torch.tensor([float("nan")]))


def test_repeated_corruption_propagates_and_unrelated_errors_are_never_retried():
    calls = []
    def invalid(latent, tiling, generator, *, dtype, device_fn):
        calls.append(dtype)
        yield torch.full((1, 2, 2, 3), float("inf"))

    with pytest.raises(patch.InvalidDecoderOutput):
        _run(invalid, generator=torch.Generator())
    assert calls == [torch.bfloat16, torch.float32]

    def cancelled(*args, **kwargs):
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        _run(cancelled, generator=torch.Generator())
