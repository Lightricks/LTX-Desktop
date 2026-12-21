"""Multiple Subject Reference (MSR) pipeline protocol."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch
    from ltx_pipelines.utils.types import OffloadMode

# Each reference still is repeated this many times before the video encode. 33 frames give 5
# latent frames. The LoRA was trained with 33, and the model card names no better value.
REFERENCE_FRAMES = 33


class MsrInputError(ValueError):
    """A run input the user can fix: a reference that cannot be read, or a script that cannot run.

    The message names the slot (``Image 2``, ``Scene``, ``the voice clip of Image 1``). Every
    other error of a run, a ``ValueError`` from a checkpoint or a tensor shape included, is an
    internal failure.
    """


@dataclass(frozen=True)
class MsrInputs:
    """The text and the reference files of one run.

    ``audio_refs`` maps a subject slot (1 to 4) to its clip. At most two slots have one.
    """

    descriptions: str
    script: str
    subjects: Sequence[str]
    scene: str | None = None
    audio_refs: dict[int, str] = field(default_factory=lambda: {})
    # 1 also biases a one-segment script, as the authors' Prompt Relay node does: the first
    # and last latent frames then barely see the script. 2 leaves a one-segment script alone.
    relay_min_segments: int = 2
    # The requested clip length. Untagged shots share what the length tags leave of it. The
    # frame grid (8k+1 frames) runs a little past it, so the frame count is not used for this.
    clip_seconds: float | None = None


class MsrPipelineLike(Protocol):
    @staticmethod
    def create(
        checkpoint_path: str,
        gemma_root: str | None,
        upsampler_path: str,
        lora_path: str,
        device: torch.device,
        lora_strength: float = 1.0,
        *,
        offload_mode: OffloadMode,
        video_vae_path: str | None = None,
        audio_vae_path: str | None = None,
        duration_head_path: str | None = None,
    ) -> "MsrPipelineLike":
        ...

    def generate(
        self,
        inputs: MsrInputs,
        *,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        output_path: str,
        mute_audio: bool = False,
    ) -> None:
        ...
