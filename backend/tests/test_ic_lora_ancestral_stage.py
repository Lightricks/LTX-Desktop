"""Ancestral Euler on the IC-LoRA stages (``AncestralStage``) and the catalog setting behind it.

The stages are real ``DiffusionStage`` objects built without a checkpoint. ``DiffusionStage.__call__``
is replaced by a fake that runs the loop it gets, so a test sees which loop a stage used.
Each test names the bug it catches.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from ltx_pipelines.ic_lora import ICLoraPipeline
from ltx_pipelines.utils.blocks import DiffusionStage

from inference.ic_lora_pipeline.ancestral_stage import AncestralStage, ancestral_stage_loops
from inference.ic_lora_pipeline.tiled_ic_lora_pipeline import TiledICLoraPipeline


class _Builder:
    """Stands in for a ``SimpleBuilder``: ``with_loras`` gives a builder back."""

    def with_loras(self, loras: object) -> _Builder:  # noqa: ARG002
        return self


def _stage(weights: dict[str, torch.Tensor] | None = None) -> DiffusionStage:
    stage = DiffusionStage.__new__(DiffusionStage)
    stage._transformer_builder = _Builder()  # noqa: SLF001
    stage._active_weights = weights  # noqa: SLF001
    return stage


@pytest.fixture
def noise_seeds(monkeypatch) -> list[int | None]:
    """The ancestral noise seed of each stage call, or None for a call without a loop (plain Euler)."""
    seeds: list[int | None] = []

    def record_seed(*args: object, noise_seed: int, **kwargs: object) -> None:  # noqa: ARG001
        seeds.append(noise_seed)

    def run_loop(self: DiffusionStage, *, loop: object = None, **kwargs: object) -> None:  # noqa: ARG001
        if loop is None:
            seeds.append(None)
        else:
            loop(torch.zeros(2), None, None, None, None)  # type: ignore[operator]

    monkeypatch.setattr("ltx_pipelines.distilled.euler_ancestral_denoising_loop", record_seed)
    monkeypatch.setattr(DiffusionStage, "__call__", run_loop)
    return seeds


def _call(stage: DiffusionStage) -> None:
    stage(denoiser=None, sigmas=None, noiser=None, modalities=None)  # type: ignore[arg-type]


def test_ancestral_stage_gives_each_stage_its_own_seed(noise_seeds: list[int | None]) -> None:
    # Bug caught: stage 2 reuses the stage 1 noise, or a later chunk reuses the noise of the first.
    template = AncestralStage.from_stage(_stage(), ancestral_stage_loops(7, torch.bfloat16))
    stage_1 = template.with_loras(())
    stage_2 = template.with_loras(())

    _call(stage_1)
    _call(stage_1)
    _call(stage_2)

    assert noise_seeds == [10007, 10008, 20007]
    with pytest.raises(RuntimeError, match="at most 2 stages"):
        template.with_loras(())


def test_ancestral_stage_keeps_the_loop_through_the_tiling_wrapper(noise_seeds: list[int | None]) -> None:
    # Bug caught: a stage with transformer tiles goes back to plain Euler.
    template = AncestralStage.from_stage(_stage(), ancestral_stage_loops(7, torch.bfloat16))
    tiled = template.with_loras(()).with_model_wrapper(lambda model, tools: model)  # noqa: ARG005

    _call(tiled)

    assert noise_seeds == [10007]


def test_ancestral_stage_shares_the_resident_weights_dict() -> None:
    # Bug caught: the ancestral copy drops the residency dict, so stage 2 builds the transformer again.
    weights: dict[str, torch.Tensor] = {}
    template = AncestralStage.from_stage(_stage(weights), ancestral_stage_loops(7, torch.bfloat16))

    stage_1 = template.with_loras(())

    assert stage_1._active_weights is weights  # noqa: SLF001


def _pipeline(monkeypatch, seen: list[DiffusionStage]) -> TiledICLoraPipeline:
    """A pipeline whose upstream ``stream_chunks`` records the stage it was given.

    A call with ``prompt="fail"`` raises after it records the stage.
    """

    def upstream_stream_chunks(self: ICLoraPipeline, **kwargs: object) -> tuple[Iterator[object], int, None]:
        seen.append(self._diffusion_stage)  # noqa: SLF001
        if kwargs.get("prompt") == "fail":
            raise RuntimeError("stream failed")
        return iter(()), 9, None

    def upstream_call(self: ICLoraPipeline, **kwargs: object) -> None:
        self.stream_chunks(**kwargs)

    monkeypatch.setattr(ICLoraPipeline, "stream_chunks", upstream_stream_chunks)
    monkeypatch.setattr(ICLoraPipeline, "__call__", upstream_call)
    pipe = TiledICLoraPipeline.__new__(TiledICLoraPipeline)
    pipe._diffusion_stage = _stage()  # noqa: SLF001
    pipe.dtype = torch.bfloat16
    return pipe


def test_euler_run_leaves_the_upstream_stage_untouched(monkeypatch) -> None:
    # Bug caught: the default sampler swaps the stage anyway.
    seen: list[DiffusionStage] = []
    pipe = _pipeline(monkeypatch, seen)
    stage = pipe._diffusion_stage  # noqa: SLF001

    pipe.stream_chunks(seed=3, sampler="euler")
    pipe.stream_chunks(seed=3)

    assert seen == [stage, stage]


def test_stream_chunks_restores_the_stage_after_an_ancestral_run(monkeypatch) -> None:
    # Bug caught: a later Euler job on the cached pipeline runs ancestral, also after a failed run.
    seen: list[DiffusionStage] = []
    pipe = _pipeline(monkeypatch, seen)
    stage = pipe._diffusion_stage  # noqa: SLF001

    pipe(seed=3, sampler="euler_ancestral")
    pipe.stream_chunks(seed=3)
    with pytest.raises(RuntimeError, match="stream failed"):
        pipe.stream_chunks(seed=3, prompt="fail", sampler="euler_ancestral")
    pipe.stream_chunks(seed=3)

    assert [type(s) for s in seen] == [AncestralStage, DiffusionStage, AncestralStage, DiffusionStage]
    assert seen[1] is stage
    assert seen[3] is stage
    assert pipe._diffusion_stage is stage  # noqa: SLF001


def test_resolve_settings_keeps_the_catalog_sampler() -> None:
    # Bug caught: the request overlay rebuilds the settings without the catalog sampler.
    from api_types import IcLoraGenerateRequest, IcLoraSettings
    from handlers.ic_lora_handler import _resolve_settings

    base = IcLoraSettings(stage_2_ic_lora=True, sampler="euler_ancestral")
    request = IcLoraGenerateRequest(conditioning_type="custom", prompt="p", skip_stage_2=False)

    assert _resolve_settings(request, base).sampler == "euler_ancestral"
    assert _resolve_settings(request, base, high_res=True).sampler == "euler_ancestral"


def test_resolve_settings_keeps_the_catalog_source_audio_opt_in() -> None:
    # Bug caught: the request overlay drops the opt-in, so Layout to Render only muxes its track.
    from api_types import IcLoraGenerateRequest, IcLoraSettings
    from handlers.ic_lora_handler import _resolve_settings

    base = IcLoraSettings(stage_2_ic_lora=True, audio_mode="source", condition_on_source_audio=True)
    request = IcLoraGenerateRequest(conditioning_type="custom", prompt="p", skip_stage_2=False)

    assert _resolve_settings(request, base).condition_on_source_audio is True
    assert _resolve_settings(request, base, high_res=True).condition_on_source_audio is True


def test_layout_to_render_catalog_entry_uses_euler_ancestral() -> None:
    # Bug caught: the shipped catalog loses the sampler, so Layout to Render runs plain Euler.
    from api_types import parse_lora_catalog

    catalog = Path(__file__).parent.parent / "runtime_config" / "lora_catalog.json"
    items = {item.id: item for item in parse_lora_catalog(catalog.read_text(encoding="utf-8")).ic_loras}

    assert items["layout-to-render"].default_settings.sampler == "euler_ancestral"
    assert items["multi-subject-reference"].default_settings.sampler == "euler"


def test_only_layout_to_render_conditions_on_source_audio() -> None:
    # Bug caught: another "source" recipe starts feeding its track to the model without its own validation.
    from api_types import parse_lora_catalog

    catalog = Path(__file__).parent.parent / "runtime_config" / "lora_catalog.json"
    items = parse_lora_catalog(catalog.read_text(encoding="utf-8")).ic_loras

    assert [item.id for item in items if item.default_settings.condition_on_source_audio] == ["layout-to-render"]
