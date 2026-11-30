"""Recover invalid native Radeon keyframe and upscale latents before denoising."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from inference.fast_video_pipeline import radeon_latent_stages as stages


class _Block:
    def __init__(self, *, bad=()):
        self._dtype = torch.bfloat16
        self.bad = bad
        self.calls = []
        self.weight = torch.tensor([[[[[2.0]]]]])

    def evaluate(self, tensor):
        self.calls.append((self._dtype, tensor.dtype))
        weight = self.weight.to(self._dtype)
        result = nn.functional.conv3d(tensor, weight)
        return torch.full_like(result, torch.nan) if self._dtype in self.bad else result


class _Upsample(_Block):
    __call__ = _Block.evaluate


class _Condition(_Block):
    def __call__(self, fn):
        return fn(self.evaluate)

    def load_conditionings(self, images, color_space):
        return images, color_space


def install(monkeypatch, *, bad=(), radeon=True):
    pipe = SimpleNamespace(image_conditioner=_Condition(bad=bad), upsampler=_Upsample(bad=bad))
    originals = (pipe.image_conditioner, pipe.upsampler)
    monkeypatch.setattr(stages, "uses_gfx1151_shared_memory", lambda *_: radeon)
    stages.protect_radeon_latent_stages(pipe, torch.device("cpu"))
    return pipe, originals


def test_recovers_fp32_upscale_and_reuses_successful_precision(monkeypatch):
    pipe, (_, original) = install(monkeypatch, bad=(torch.bfloat16,))
    latent = torch.ones((1, 1, 1, 8, 8), dtype=torch.bfloat16)
    assert torch.equal(pipe.upsampler(latent), 2 * latent)
    assert torch.equal(pipe.upsampler(latent), 2 * latent)
    assert original.calls == [(torch.bfloat16, torch.bfloat16), (torch.float32, torch.float32),
                              (torch.float32, torch.float32)]
    assert original._dtype == torch.bfloat16


def test_preserves_keyframe_bindings_strengths_and_output_dtype(monkeypatch):
    pipe, (original, _) = install(monkeypatch, bad=(torch.bfloat16,))
    frames = [(i, 0.7, torch.full((1, 1, 1, 4, 4), i, dtype=torch.bfloat16)) for i in (0, 36, 72, 108, 144)]
    assert pipe.image_conditioner.load_conditionings(frames, None) == (frames, None)
    results = pipe.image_conditioner(lambda enc: [(i, strength, enc(image)) for i, strength, image in frames])
    assert [(i, s) for i, s, _ in results] == [(i, s) for i, s, _ in frames]
    assert all(latent.dtype == image.dtype and torch.equal(latent, 2 * image)
               for (_, _, latent), (_, _, image) in zip(results, frames, strict=True))
    assert original.calls == [(torch.bfloat16, torch.bfloat16)] + [(torch.float32, torch.float32)] * 5


def test_fp32_failure_stops_without_repeating_denoise(monkeypatch):
    pipe, (_, original) = install(monkeypatch, bad=(torch.float32, torch.bfloat16))
    with pytest.raises(FloatingPointError, match="spatial upsampler.*in FP32"):
        pipe.upsampler(torch.ones((1, 1, 1, 1, 1), dtype=torch.bfloat16))
    assert len(original.calls) == 2


def test_invalid_input_is_rejected_before_model_invocation(monkeypatch):
    pipe, (condition, upscale) = install(monkeypatch)
    invalid = torch.full((1, 1, 1, 1, 1), float("inf"), dtype=torch.bfloat16)
    with pytest.raises(FloatingPointError, match="keyframe.*received"):
        pipe.image_conditioner(lambda enc: enc(invalid))
    with pytest.raises(FloatingPointError, match="upsampler.*received"):
        pipe.upsampler(invalid)
    assert condition.calls == upscale.calls == []


def test_healthy_bf16_stays_on_first_path_and_other_targets_bypass(monkeypatch):
    pipe, (_, original) = install(monkeypatch)
    x = torch.ones((1, 1, 1, 4, 4), dtype=torch.bfloat16)
    assert pipe.upsampler(x).dtype == x.dtype
    assert original.calls == [(torch.bfloat16, torch.bfloat16)]
    other, originals = install(monkeypatch, radeon=False)
    assert (other.image_conditioner, other.upsampler) == originals
