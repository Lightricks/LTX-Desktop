"""Ancestral Euler on every ``ICLoraPipeline`` stage, without a fork of ``stream_chunks``.

Upstream 1.6.3 samples each IC-LoRA stage with ``euler_denoising_loop``. ltxv-api runs
Layout To Render with ancestral Euler on both stages, the sampler that public
``DistilledPipeline`` uses for 2.5. ``stream_chunks`` calls ``self._diffusion_stage.with_loras``
once per stage, in stage order, while it builds the chunk stream. :class:`AncestralStage`
takes the loop of the next stage at that call, so stage 1 seeds its noise at
``seed + 10000`` and stage 2 at ``seed + 20000``, as ``DistilledPipeline`` does.

Remove once upstream ``ICLoraPipeline`` takes a sampler per stage.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from ltx_core.components.noisers import Noiser
from ltx_core.loader.lora_request import LoraPathStrengthAndSDOps
from ltx_core.types import LatentState
from ltx_pipelines.distilled import (
    ANCESTRAL_NOISE_SEED_OFFSET,
    ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET,
    ancestral_sampler_kwargs,
)
from ltx_pipelines.utils.blocks import DenoisingLoop, DiffusionStage
from ltx_pipelines.utils.types import Denoiser, ModalitySpec, VideoAudio

_STAGE_SEED_OFFSETS = (ANCESTRAL_NOISE_SEED_OFFSET, ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET)


def ancestral_stage_loops(seed: int, dtype: torch.dtype) -> Iterator[DenoisingLoop]:
    """One ancestral loop for each stage, in stage order. Each loop moves its seed on per chunk."""
    for offset in _STAGE_SEED_OFFSETS:
        yield ancestral_sampler_kwargs(seed, dtype, offset)["loop"]
    raise RuntimeError(f"An ancestral IC-LoRA run has at most {len(_STAGE_SEED_OFFSETS)} stages")


class AncestralStage(DiffusionStage):
    """A ``DiffusionStage`` whose calls default to the loop of their stage.

    ``with_loras`` starts a stage, so its copy takes the next loop. The other copies
    (``with_model_wrapper`` for transformer tiles, ``with_active_weights``) keep their loop.
    """

    _stage_loops: Iterator[DenoisingLoop]
    _loop: DenoisingLoop | None = None

    @classmethod
    def from_stage(cls, stage: DiffusionStage, loops: Iterator[DenoisingLoop]) -> AncestralStage:
        """Copy ``stage``, with the same builder and the same resident weights dict."""
        new = cls.__new__(cls)
        new.__dict__.update(stage.__dict__)
        new._stage_loops = loops
        return new

    def with_loras(self, loras: tuple[LoraPathStrengthAndSDOps, ...]) -> DiffusionStage:
        new = super().with_loras(loras)
        assert isinstance(new, AncestralStage)
        new._loop = next(self._stage_loops)
        return new

    def __call__(
        self,
        denoiser: Denoiser,
        sigmas: torch.Tensor,
        noiser: Noiser,
        modalities: VideoAudio[ModalitySpec],
        loop: DenoisingLoop | None = None,
        max_batch_size: int = 1,
    ) -> VideoAudio[LatentState]:
        return super().__call__(
            denoiser=denoiser,
            sigmas=sigmas,
            noiser=noiser,
            modalities=modalities,
            loop=self._loop if loop is None else loop,
            max_batch_size=max_batch_size,
        )
