"""Where MSR places its reference clips in time. The LoRA was trained on this layout.

Each reference is a still repeated over ``REFERENCE_FRAMES`` (33) pixel frames, so 5 latent
frames. Slot ``i`` of ``N`` starts ``N - i`` pixel frames before the clip, so with the scene
the five slots start at -5, -4, -3, -2 and -1 and overlap the output in time; only the slot
embedding tells them apart. A change to the spacing (one clip after another, or a gap) moves
every reference to positions the LoRA never saw, and the run still produces a video.
"""

from __future__ import annotations

import torch

from ltx_core.components.patchifiers import VideoLatentPatchifier
from ltx_core.tools import VideoLatentTools
from ltx_core.types import VideoLatentShape

from inference.msr.checkpoint import SlotEmbedding
from inference.msr.conditioning import ReferenceStill, video_reference_items
from inference.msr.msr_pipeline_protocol import REFERENCE_FRAMES

_CHANNELS = 4
_FPS = 24.0


def _zero_slots() -> SlotEmbedding:
    frequencies = torch.ones(2)
    return SlotEmbedding(
        frequencies=frequencies,
        weight_in=torch.zeros(3, 1 + 2 * frequencies.numel()),
        bias_in=torch.zeros(3),
        weight_out=torch.zeros(_CHANNELS, 3),
        bias_out=torch.zeros(_CHANNELS),
    )


def _encode(clip: torch.Tensor) -> torch.Tensor:
    # A causal 8x video VAE: 33 pixel frames -> 5 latent frames, 32x32 pixels -> 1 token.
    assert clip.shape[2] == REFERENCE_FRAMES
    frames = 1 + (clip.shape[2] - 1) // 8
    return torch.zeros(1, _CHANNELS, frames, clip.shape[3] // 32, clip.shape[4] // 32)


def _reference_time_spans(slot_count: int) -> list[list[tuple[float, float]]]:
    """Per slot, the (start, end) pixel-frame span of each of its latent frames."""
    tools = VideoLatentTools(
        patchifier=VideoLatentPatchifier(patch_size=1),
        target_shape=VideoLatentShape(batch=1, channels=_CHANNELS, frames=3, height=1, width=1),
        fps=_FPS,
    )
    state = tools.create_initial_state(device="cpu", dtype=torch.float32)
    output_tokens = state.latent.shape[1]
    stills = [
        ReferenceStill(
            pixels=torch.zeros(1, 3, 32, 32, dtype=torch.uint8),
            is_scene=index == slot_count - 1,
            source_size=(32, 32),
        )
        for index in range(slot_count)
    ]
    items = video_reference_items(
        stills, slots=_zero_slots(), encode=_encode, height=32, width=32,
        dtype=torch.float32, device=torch.device("cpu"),
    )
    for item in items:
        state = item.apply_to(state, tools)
    spans = (state.positions[0, 0, output_tokens:] * _FPS).round().tolist()
    per_slot = len(spans) // slot_count
    return [
        [(start, end) for start, end in spans[slot * per_slot : (slot + 1) * per_slot]]
        for slot in range(slot_count)
    ]


def _clip_starting_at(offset: int) -> list[tuple[float, float]]:
    # Causal first frame: latent 0 covers one pixel frame, every later one covers eight.
    return [(offset, offset + 1)] + [(offset + 8 * k - 7, offset + 8 * k + 1) for k in range(1, 5)]


def test_five_reference_clips_start_at_minus_five_through_minus_one() -> None:
    assert _reference_time_spans(5) == [_clip_starting_at(offset) for offset in (-5, -4, -3, -2, -1)]


def test_fewer_references_still_end_one_frame_before_the_clip() -> None:
    assert _reference_time_spans(2) == [_clip_starting_at(-2), _clip_starting_at(-1)]
