"""Tests for inference.transformer_residency over upstream DiffusionStage.with_active_weights.

The stages are real ``DiffusionStage`` objects over real builders that never read a
checkpoint, so the upstream ``with_active_weights`` / ``release_transformer`` /
``_shares_weights`` / ``with_loras`` code runs unchanged. A registry subclass records releases.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ltx_core.allocator_trim_strategy import AllocatorTrimStrategy
from ltx_core.loader.partitioners import DenseBlockPartitioner
from ltx_core.loader.registry import ModelRegistry
from ltx_core.loader.simple_builder import SimpleBuilder
from ltx_core.loader.streaming_builder import StreamingBuilder, StreamingConfig
from ltx_pipelines.utils.blocks import DiffusionStage

from inference import transformer_residency as residency


def _stage(builder: object) -> DiffusionStage:
    stage = DiffusionStage.__new__(DiffusionStage)
    stage._transformer_builder = builder  # noqa: SLF001
    stage._active_weights = None  # noqa: SLF001
    stage._alloc_trim_strategy = AllocatorTrimStrategy.DEFER  # noqa: SLF001
    return stage


class _RecordingRegistry(ModelRegistry):
    """A real registry that records every ``release_active_models`` call."""

    def __init__(self) -> None:
        super().__init__()
        self.released: list[MutableMapping[str, torch.Tensor]] = []

    def release_active_models(self, dst: MutableMapping[str, torch.Tensor]) -> None:
        self.released.append(dst)
        super().release_active_models(dst)


def _simple_builder(partitioners: tuple[object, ...] = ()) -> SimpleBuilder:
    # Never built here: the stages under test only read the builder's type, registry and partitioners.
    return SimpleBuilder(object, (Path("never-read.safetensors"),), partitioners=partitioners, registry=_RecordingRegistry())  # type: ignore[arg-type]


def _released(builder: SimpleBuilder) -> list[MutableMapping[str, torch.Tensor]]:
    registry = builder.registry
    assert isinstance(registry, _RecordingRegistry)
    return registry.released


def _builder_of(stage: DiffusionStage) -> object:
    return stage._transformer_builder  # noqa: SLF001


def _weights(stage: DiffusionStage) -> dict[str, torch.Tensor] | None:
    return stage._active_weights  # noqa: SLF001


@pytest.fixture(autouse=True)
def _isolated(monkeypatch) -> list[int]:
    cleanups: list[int] = []
    monkeypatch.setattr(residency, "_enabled", True)
    monkeypatch.setattr(residency, "_bound", [])
    monkeypatch.setattr(residency, "cleanup_memory", lambda: cleanups.append(1))
    return cleanups


def test_bind_gives_wrapper_and_inner_stages_their_own_shared_dict() -> None:
    # Fast / A2V hold ``stage`` on the inner pipeline; Retake holds it on the wrapper.
    builder = _simple_builder()
    inner = SimpleNamespace(stage=_stage(builder), _diffusion_stage=_stage(builder))
    wrapper = SimpleNamespace(stage=_stage(builder), pipeline=inner)

    assert residency.bind(wrapper) == 3

    assert _weights(inner.stage) == {}
    assert _weights(inner.stage) is _weights(inner._diffusion_stage)
    assert _weights(wrapper.stage) == {}
    assert _weights(wrapper.stage) is not _weights(inner.stage)


def test_bind_reaches_the_upstream_stage_under_the_slot_state() -> None:
    # GPU slot: MsrPipelineState.pipeline (LTXMsrPipeline).pipeline (MsrPipeline)._diffusion_stage.
    upstream = SimpleNamespace(_diffusion_stage=_stage(_simple_builder()))
    slot_state = SimpleNamespace(pipeline=SimpleNamespace(pipeline=upstream))

    assert residency.bind(slot_state) == 1

    assert _weights(upstream._diffusion_stage) == {}


def test_with_loras_copies_share_the_bound_dict() -> None:
    # MSR and IC-LoRA call ``with_loras`` per stage; the copy must reuse the same allocation.
    pipeline = SimpleNamespace(_diffusion_stage=_stage(_simple_builder()))
    residency.bind(pipeline)

    copy = pipeline._diffusion_stage.with_loras(())

    assert _weights(copy) is _weights(pipeline._diffusion_stage)


def test_bind_while_disabled_clears_the_dict_and_binds_nothing(monkeypatch) -> None:
    monkeypatch.setattr(residency, "_enabled", False)
    builder = _simple_builder()
    pipeline = SimpleNamespace(stage=_stage(builder).with_active_weights({"w": torch.ones(1)}))

    assert residency.bind(pipeline) == 0

    assert _weights(pipeline.stage) is None


def test_evict_releases_each_filled_dict_once_and_keeps_the_binding(caplog) -> None:
    # A chunked run decodes a window, then builds the next window into the same dict.
    builder = _simple_builder()
    pipeline = SimpleNamespace(stage=_stage(builder), _diffusion_stage=_stage(builder))
    residency.bind(pipeline)
    weights = _weights(pipeline.stage)
    assert weights is not None

    weights["w"] = torch.ones(256, dtype=torch.float32)
    with caplog.at_level("INFO", logger=residency.logger.name):
        residency.evict()
    assert len(_released(builder)) == 1
    assert weights == {}
    assert "released" in caplog.text

    weights["w"] = torch.ones(1)
    residency.evict()
    assert len(_released(builder)) == 2


def test_evict_skips_an_empty_dict_but_still_reclaims_the_allocator(_isolated: list[int]) -> None:
    builder = _simple_builder()
    residency.bind(SimpleNamespace(stage=_stage(builder)))
    _isolated.clear()

    residency.evict()

    assert _released(builder) == []
    assert _isolated == [1]


def test_bind_releases_the_previous_generation_first() -> None:
    builder = _simple_builder()
    first = SimpleNamespace(stage=_stage(builder))
    residency.bind(first)
    previous = _weights(first.stage)
    assert previous is not None
    previous["w"] = torch.ones(1)

    residency.bind(SimpleNamespace(stage=_stage(builder)))

    assert previous == {}
    assert len(_released(builder)) == 1
    assert _released(builder)[0] is previous


def test_turning_residency_off_releases_at_once() -> None:
    builder = _simple_builder()
    pipeline = SimpleNamespace(stage=_stage(builder))
    residency.bind(pipeline)
    weights = _weights(pipeline.stage)
    assert weights is not None
    weights["w"] = torch.ones(1)

    residency.set_enabled(False)

    assert weights == {}
    assert residency.is_enabled() is False


def test_a_streaming_stage_is_a_no_op_on_release() -> None:
    # Upstream ignores the dict for a StreamingBuilder; release must not reach a registry.
    base = _simple_builder()
    streaming = StreamingBuilder(base, StreamingConfig("transformer_blocks", "cpu"))
    pipeline = SimpleNamespace(stage=_stage(streaming))
    residency.bind(pipeline)
    weights = _weights(pipeline.stage)
    assert weights is not None
    weights["w"] = torch.ones(1)

    residency.evict()

    assert list(weights) == ["w"]
    assert _released(base) == []


def test_stage_call_logs_a_build_then_a_reuse(caplog) -> None:
    # Bug caught: the build/reuse check is inverted, or it reads a dict other than the bound one.
    pipeline = SimpleNamespace(_diffusion_stage=_stage(_simple_builder()))
    residency.bind(pipeline)
    stage_1 = pipeline._diffusion_stage.with_loras(())
    weights = _weights(stage_1)
    assert weights is not None

    with caplog.at_level("INFO", logger=residency.logger.name):
        with residency.logged_stage_call(stage_1):
            weights["w"] = torch.ones(1)
        built = caplog.text
        caplog.clear()
        with residency.logged_stage_call(pipeline._diffusion_stage.with_loras(())):
            pass

    assert "stage builds the transformer" in built and "stage built the resident transformer" in built
    assert "reuses" not in built
    assert "stage reuses the resident transformer" in caplog.text
    assert "stage ran on the resident transformer" in caplog.text
    assert "builds" not in caplog.text


def test_stage_call_without_a_bound_dict_logs_nothing(monkeypatch, caplog) -> None:
    # Bug caught: every stage call writes residency lines, also with residency off.
    monkeypatch.setattr(residency, "_enabled", False)
    pipeline = SimpleNamespace(_diffusion_stage=_stage(_simple_builder()))
    residency.bind(pipeline)
    unbound = _stage(_simple_builder()).with_active_weights({})

    with caplog.at_level("INFO", logger=residency.logger.name):
        with residency.logged_stage_call(pipeline._diffusion_stage):
            pass
        with residency.logged_stage_call(unbound):
            pass

    assert "[transformer-residency]" not in caplog.text


def test_stage_call_that_leaves_the_dict_empty_logs_a_stream(caplog) -> None:
    # Bug caught: a streaming load claims that it built a resident transformer.
    streaming = StreamingBuilder(_simple_builder(), StreamingConfig("transformer_blocks", "cpu"))
    pipeline = SimpleNamespace(stage=_stage(streaming))
    residency.bind(pipeline)

    with caplog.at_level("INFO", logger=residency.logger.name):
        with residency.logged_stage_call(pipeline.stage):
            pass

    assert "the resident dict stays empty" in caplog.text
    assert "built" not in caplog.text


def test_a_pipeline_without_diffusion_stages_binds_nothing() -> None:
    # Image pipelines (Z-Image) have no DiffusionStage.
    assert residency.bind(SimpleNamespace(pipeline=object(), stage="not a stage")) == 0


def test_forget_releases_and_drops_the_record() -> None:
    # Bug caught: a pipeline that left the GPU slot stays owned by the record until the next job.
    builder = _simple_builder()
    pipeline = SimpleNamespace(stage=_stage(builder))
    residency.bind(pipeline)
    weights = _weights(pipeline.stage)
    assert weights is not None
    weights["w"] = torch.ones(1)

    residency.forget()

    assert weights == {}
    assert residency._bound == []  # noqa: SLF001
    weights["w"] = torch.ones(1)
    residency.evict()
    assert len(_released(builder)) == 1


@pytest.mark.parametrize(("env", "killed"), [(None, False), ("1", False), ("0", True)])
def test_only_an_explicit_env_zero_is_the_kill_switch(monkeypatch, env: str | None, killed: bool) -> None:
    # Bug caught: an unset env blocks residency, or "0" fails to block it.
    if env is None:
        monkeypatch.delenv("DIFFUSION_STAGE_CACHE_ENABLED", raising=False)
    else:
        monkeypatch.setenv("DIFFUSION_STAGE_CACHE_ENABLED", env)

    assert residency.env_kill_switch() is killed


@pytest.mark.parametrize("drop", ["unload_gpu_pipeline", "evict_resident_pipeline"])
def test_dropping_the_gpu_slot_forgets_the_residency_record(
    test_state, create_fake_model_files, monkeypatch, drop: str
) -> None:
    # Bug caught: a swap or unload leaves the old pipeline's stages and registry alive in the record.
    forgotten: list[int] = []
    monkeypatch.setattr("handlers.pipelines_handler.transformer_residency.forget", lambda: forgotten.append(1))
    create_fake_model_files()
    test_state.pipelines.load_gpu_pipeline("fast")

    getattr(test_state.pipelines, drop)()

    assert forgotten == [1]
    assert test_state.state.gpu_slot is None


def _partitioners(stage: DiffusionStage) -> tuple[object, ...]:
    builder = _builder_of(stage)
    assert isinstance(builder, SimpleBuilder)
    return tuple(builder.partitioners)


def test_bind_loads_a_plain_builder_per_block() -> None:
    # One whole-transformer unit makes a LoRA build into the dict hold two full copies.
    builder = _simple_builder()
    pipeline = SimpleNamespace(stage=_stage(builder))

    residency.bind(pipeline)

    (partitioner,) = _partitioners(pipeline.stage)
    assert isinstance(partitioner, DenseBlockPartitioner)
    assert partitioner.blocks_prefix == "transformer_blocks"
    assert _builder_of(pipeline.stage).registry is builder.registry  # type: ignore[attr-defined]
    assert _weights(pipeline.stage) == {}


def test_bind_keeps_a_builder_that_already_has_partitioners() -> None:
    builder = _simple_builder((DenseBlockPartitioner("transformer_blocks"),))
    pipeline = SimpleNamespace(stage=_stage(builder))

    residency.bind(pipeline)

    assert _builder_of(pipeline.stage) is builder


def test_bind_while_disabled_leaves_the_builder_alone(monkeypatch) -> None:
    monkeypatch.setattr(residency, "_enabled", False)
    builder = _simple_builder()
    pipeline = SimpleNamespace(stage=_stage(builder))

    residency.bind(pipeline)

    assert _builder_of(pipeline.stage) is builder


def test_a_disabled_bind_after_an_enabled_one_restores_the_cold_loader() -> None:
    # Bug caught: the per-block split from a resident job outlives it, so a warm run with
    # residency off loads differently from a cold one.
    builder = _simple_builder()
    pipeline = SimpleNamespace(stage=_stage(builder), _diffusion_stage=_stage(builder))
    residency.bind(pipeline)
    assert len(_partitioners(pipeline.stage)) == 1

    residency.set_enabled(False)
    residency.bind(pipeline)

    for stage in (pipeline.stage, pipeline._diffusion_stage):
        assert _partitioners(stage) == ()
        assert _builder_of(stage) == builder
        assert _weights(stage) is None


def test_a_disabled_bind_keeps_partitioners_it_did_not_add(monkeypatch) -> None:
    monkeypatch.setattr(residency, "_enabled", False)
    own = DenseBlockPartitioner("transformer_blocks")
    pipeline = SimpleNamespace(stage=_stage(_simple_builder((own,))))

    residency.bind(pipeline)

    assert _partitioners(pipeline.stage) == (own,)


def test_holds_weights_only_while_a_bound_dict_is_filled() -> None:
    pipeline = SimpleNamespace(stage=_stage(_simple_builder()))
    residency.bind(pipeline)
    assert not residency.holds_weights()

    weights = _weights(pipeline.stage)
    assert weights is not None
    weights["w"] = torch.ones(1)
    assert residency.holds_weights()

    residency.evict()
    assert not residency.holds_weights()
