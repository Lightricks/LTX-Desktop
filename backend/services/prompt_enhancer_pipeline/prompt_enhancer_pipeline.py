"""Prompt enhancer pipeline protocol definitions."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import Protocol, runtime_checkable

from services.prompt_enhancement.i2v_frames import KeyframeStill, SceneFrame, VideoRole


@runtime_checkable
class LocalPromptEnhancer(Protocol):
    """A local enhancer that is ready to use: Gemma once created, or Qwen."""

    def loaded(self) -> AbstractContextManager[None]:
        """Keep the model loaded for every enhance call inside the block."""
        ...

    def enhance_t2v(
        self,
        prompt: str,
        system_prompt: str | None,
        seed: int,
        negative_prompt: str = "",
        max_output_tokens: int | None = None,
        block_repeats: bool = True,
        reply_start: str = "",
    ) -> str:
        """``block_repeats=False`` lets the reply repeat its own phrases, for text whose format
        repeats them, such as an MSR script's shot openings. ``reply_start`` is the start of the
        answer, handed to the model to continue; the returned text begins with it."""
        ...

    def enhance_i2v(
        self,
        prompt: str,
        image_path: str,
        system_prompt: str | None,
        seed: int,
        last_image_path: str | None = None,
        keyframes: list[KeyframeStill] | None = None,
        duration: int | None = None,
        fps: int | None = None,
        negative_prompt: str = "",
    ) -> str:
        ...

    def enhance_with_video_frames(
        self,
        prompt: str,
        frames: Sequence[SceneFrame],
        system_prompt: str | None,
        seed: int,
        role: VideoRole,
        negative_prompt: str = "",
    ) -> str:
        ...


@runtime_checkable
class PromptEnhancerPipeline(LocalPromptEnhancer, Protocol):
    @staticmethod
    def create(gemma_root: str, device: str) -> "PromptEnhancerPipeline":
        ...
