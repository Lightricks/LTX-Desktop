"""Keep one transformer resident across the DiffusionStage calls of one generation (EXPERIMENTAL).

``DiffusionStage`` builds the transformer on every call and frees it on exit. A two-stage
distilled run builds the same ~22B transformer twice (about 40 s per build on an RTX 5090).
ltx-pipelines 1.6.3 ``DiffusionStage.with_active_weights`` shares one weight dict across a
stage and every copy made from it (``with_loras`` and similar): the first build fills it,
later builds reuse it or rewrite only the weights a LoRA switch touches, and nothing is
freed until ``release_transformer()``. A streaming stage ignores the dict.

GENERATION-SCOPED: a transformer kept past its generation sits in VRAM next to the next
job's text encoder and VAE (RTX 5090: ~42 GB reserved on a 31.8 GB card, shared-memory
fallback). ``GenerationHandler.start_generation`` calls :func:`bind`, which releases the
previous generation's weights first. Every other path that needs the VRAM back (queue
runner before execute, API generations, DiffVAE decode) calls :func:`evict`. ``evict``
keeps the stages bound: a chunked run decodes each window and then builds the next one
into the same dict, which the next ``evict`` must free again.

Requires strict sequentiality: ``start_generation`` / ``start_api_generation`` refuse a
second generation under the state lock, so nothing evicts a transformer mid-denoise.

A pipeline that leaves the GPU slot must not stay recorded here: :func:`forget` releases and
drops the record, and the pipelines handler calls it wherever it drops the slot.

Toggle: ``AppSettings.diffusion_stage_cache_enabled`` (default off), pushed through
:func:`set_enabled` on every generation. A job can also ask for residency
(``start_generation(resident_transformer=True)``: a two-stage IC-LoRA or MSR job with a full
load on CUDA). Env ``DIFFUSION_STAGE_CACHE_ENABLED`` sets the value before any setting is
pushed; set explicitly to ``"0"`` it is a global kill switch (:func:`env_kill_switch`) that
overrides both the Settings toggle and job requests. Unset, it changes nothing.

Logs, all tagged ``[transformer-residency]``: ``bound`` at bind, one build or reuse line before
and after each stage call (:func:`logged_stage_call`, run by the ``diffusion_interrupt`` wrapper),
and ``released`` when a filled dict is freed.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, cast

import torch
from ltx_core.loader.partitioners import DenseBlockPartitioner
from ltx_core.loader.simple_builder import SimpleBuilder
from ltx_pipelines.utils.blocks import DiffusionStage
from ltx_pipelines.utils.helpers import cleanup_memory

logger = logging.getLogger(__name__)

_GIB = 1024**3
# Fast / A2V / skip-stage-2 / Retake hold ``stage``; IC-LoRA and MSR hold ``_diffusion_stage``.
_STAGE_ATTRS = ("stage", "_diffusion_stage")
# The transformer's numbered blocks, as the upstream streaming builder splits them.
_BLOCKS_PREFIX = "transformer_blocks"
# Bounds the walk so a ``.pipeline`` attribute that always yields a new object cannot loop.
_MAX_PIPELINE_DEPTH = 4

_ENV = "DIFFUSION_STAGE_CACHE_ENABLED"

_lock = threading.Lock()
_enabled = os.environ.get(_ENV, "0") != "0"
_bound: list[tuple[DiffusionStage, dict[str, torch.Tensor]]] = []


def is_enabled() -> bool:
    return _enabled


def env_kill_switch() -> bool:
    """True when the env sets ``DIFFUSION_STAGE_CACHE_ENABLED=0`` explicitly: residency stays off for every job."""
    return os.environ.get(_ENV) == "0"


def set_enabled(value: bool) -> None:
    """Turn residency on or off for the next :func:`bind`. Turning it off releases at once."""
    global _enabled
    if not value:
        evict()
    _enabled = value


def _owners(slot_content: object) -> Iterator[object]:
    """Yield the GPU slot content and the objects down its ``.pipeline`` chain (state, wrapper, upstream)."""
    owner: object | None = slot_content
    for _ in range(_MAX_PIPELINE_DEPTH):
        if owner is None:
            return
        yield owner
        owner = getattr(owner, "pipeline", None)


@dataclass(frozen=True, slots=True)
class _ResidencyBlocks(DenseBlockPartitioner):
    """The per-block split :func:`_loads_per_block` adds, so a later bind can take it off again."""


def _loads_per_block(stage: DiffusionStage) -> DiffusionStage:
    """Give a plain builder one load unit per transformer block.

    Without partitioners the whole transformer is one unit. A LoRA build into a filled
    ``active_weights`` dict then reads the whole clean transformer next to the dict before it
    fuses into it (``StateLoader.load_unit``), and a LoRA switch between stages does the same
    for the keys it rewrites: two full copies on the GPU (~38 GiB reserved for the 22B model).
    Per block, that extra copy is one block. A streaming builder already splits per block.
    """
    builder: object = getattr(stage, "_transformer_builder", None)
    if not isinstance(builder, SimpleBuilder) or builder.partitioners:  # pyright: ignore[reportUnknownMemberType]
        return stage
    per_block = builder.with_partitioner(_ResidencyBlocks(_BLOCKS_PREFIX))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    return stage.with_builder(cast(Any, per_block))  # pyright: ignore[reportUnknownMemberType]


def _loads_as_built(stage: DiffusionStage) -> DiffusionStage:
    """Undo :func:`_loads_per_block`: a warm pipeline bound with residency off loads like a cold one."""
    builder: object = getattr(stage, "_transformer_builder", None)
    if not isinstance(builder, SimpleBuilder):
        return stage
    partitioners = cast(tuple[object, ...], builder.partitioners)  # pyright: ignore[reportUnknownMemberType]
    if not any(isinstance(p, _ResidencyBlocks) for p in partitioners):
        return stage
    kept = tuple(p for p in partitioners if not isinstance(p, _ResidencyBlocks))
    return stage.with_builder(cast(Any, replace(builder, partitioners=kept)))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]


def bind(slot_content: object) -> int:
    """Rebind the DiffusionStages of the GPU slot content for one generation.

    The slot holds a pipeline state whose ``.pipeline`` is the Desktop wrapper, whose
    ``.pipeline`` is the upstream pipeline; any of them can own a stage. Releases the weights
    of the previous binding first. When enabled, each owner gets one fresh dict shared by
    all its stages (one ``ModelRegistry`` per pipeline), and a plain builder loads per block;
    when disabled, its stages get none, the per-block split an earlier bind added is taken off,
    and each call builds and frees as on a cold pipeline. Returns the number of stages bound to a dict.
    """
    evict()
    bound: list[tuple[DiffusionStage, dict[str, torch.Tensor]]] = []
    for owner in _owners(slot_content):
        weights: dict[str, torch.Tensor] | None = {} if _enabled else None
        for attr in _STAGE_ATTRS:
            stage = getattr(owner, attr, None)
            if not isinstance(stage, DiffusionStage):
                continue
            loader = _loads_as_built(stage) if weights is None else _loads_per_block(stage)
            rebound = loader.with_active_weights(weights)
            setattr(owner, attr, rebound)
            if weights is not None:
                bound.append((rebound, weights))
    with _lock:
        _bound[:] = bound
    if bound:
        logger.info("[transformer-residency] bound %d stage(s)", len(bound))
    return len(bound)


def _gib(weights: dict[str, torch.Tensor]) -> float:
    return sum(t.numel() * t.element_size() for t in weights.values()) / _GIB


def _resident_dict(stage: DiffusionStage) -> dict[str, torch.Tensor] | None:
    """The bound dict ``stage`` builds into, or None. Upstream has no public getter for it."""
    weights: object = getattr(stage, "_active_weights", None)
    if not isinstance(weights, dict):
        return None
    with _lock:
        bound = any(weights is shared for _, shared in _bound)
    return weights if bound else None  # pyright: ignore[reportUnknownVariableType]


@contextmanager
def logged_stage_call(stage: DiffusionStage) -> Iterator[None]:
    """Log whether one ``DiffusionStage`` call builds the resident transformer or reuses it.

    Upstream logs neither. Nothing is logged for a stage without a bound dict, or when the call raises.
    """
    weights = _resident_dict(stage)
    if weights is None:
        yield
        return
    reuse = bool(weights)
    # Upstream fills the dict only from a SimpleBuilder; a streaming build ignores it.
    if not getattr(stage, "_shares_weights", True):
        logger.info("[transformer-residency] stage streams its weights; residency does not apply")
    elif reuse:
        logger.info("[transformer-residency] stage reuses the resident transformer (%.2f GiB)", _gib(weights))
    else:
        logger.info("[transformer-residency] stage builds the transformer into the resident dict")
    started = time.monotonic()
    yield
    elapsed = time.monotonic() - started
    if not weights:
        logger.info("[transformer-residency] stage streamed in %.1f s; the resident dict stays empty", elapsed)
    else:
        logger.info(
            "[transformer-residency] stage %s in %.1f s; %.2f GiB resident",
            "ran on the resident transformer" if reuse else "built the resident transformer",
            elapsed,
            _gib(weights),
        )


def evict() -> None:
    """Free every transformer held through a bound dict. Always reclaims the allocator.

    ``cleanup_memory()`` runs even with nothing bound, so a job's source encode does not start
    against a Windows CUDA allocator that still reports ``free=0``.
    """
    with _lock:
        filled = {id(weights): (stage, weights) for stage, weights in _bound if weights}
    resident = sum(t.numel() * t.element_size() for _, weights in filled.values() for t in weights.values())
    for stage, _ in filled.values():
        stage.release_transformer()
    if resident:
        logger.info(
            "[transformer-residency] released %.2f GiB of resident transformer weights",
            resident / _GIB,
        )
    cleanup_memory()


def holds_weights() -> bool:
    """Whether a bound dict still holds a transformer (a run that stopped before its decode)."""
    with _lock:
        return any(weights for _, weights in _bound)


def forget() -> None:
    """Release and drop the record. Call when the GPU slot drops its pipeline.

    Not part of :func:`evict`: the chunked decode evicts between windows and the next window
    fills the same dict, which a later ``evict`` must still free.
    """
    evict()
    with _lock:
        _bound.clear()
