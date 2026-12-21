"""Conditioning items for MSR reference images and reference audio.

Reference images sit before the clip in time. Slot ``i`` of ``N`` starts ``N - i`` pixel frames
before frame 0, so the slots overlap and only the learned slot embedding tells them apart.
Reference audio sits in fixed windows before time 0, one window of ``slot_seconds`` for each
image slot, whether or not that slot has a clip.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from ltx_core.components.patchifiers import AudioPatchifier, get_pixel_coords
from ltx_core.conditioning import AudioConditionByReferenceLatent
from ltx_core.conditioning.item import ConditioningItem
from ltx_core.conditioning.mask_utils import extend_keyframes_mask, update_attention_mask
from ltx_core.tools import LatentTools, VideoLatentTools
from ltx_core.types import AudioLatentShape, DenoiseMask, LatentState, VideoLatentShape

from inference.msr.checkpoint import MsrCheckpoint, SlotEmbedding
from inference.msr.msr_pipeline_protocol import REFERENCE_FRAMES
from inference.msr.reference_images import fit_reference

MAX_SUBJECTS = 4
MAX_AUDIO_REFERENCES = 2


def slot_frame_offset(slot_index: int, slot_count: int) -> int:
    """Pixel-frame offset of slot ``slot_index`` (from 0) among ``slot_count`` slots."""
    return -(slot_count - slot_index)


class MsrVideoReference(ConditioningItem):
    """A clean reference latent appended at a negative pixel-frame offset.

    ``VideoConditionByKeyframeIndex`` applies the causal first-frame fix only at offset 0. The
    LoRA was trained with the fix on every slot, so this item applies it always.
    """

    def __init__(self, latent: torch.Tensor, frame_idx: int) -> None:
        self.latent = latent
        self.frame_idx = frame_idx

    def apply_to(self, latent_state: LatentState, latent_tools: LatentTools) -> LatentState:
        if not isinstance(latent_tools, VideoLatentTools):
            raise TypeError("MsrVideoReference needs video latent tools")
        tokens = latent_tools.patchifier.patchify(self.latent)
        latent_coords = latent_tools.patchifier.get_patch_grid_bounds(
            output_shape=VideoLatentShape.from_torch_shape(self.latent.shape),
            device=self.latent.device,
        )
        positions = get_pixel_coords(
            latent_coords=latent_coords, scale_factors=latent_tools.scale_factors, causal_fix=True
        )
        positions[:, 0, ...] += self.frame_idx
        positions = positions.to(dtype=torch.float32)
        positions[:, 0, ...] /= latent_tools.fps

        denoise_mask = torch.zeros((*tokens.shape[:2], 1), device="cpu", dtype=self.latent.dtype)
        attention_mask = update_attention_mask(
            latent_state=latent_state,
            attention_mask=None,
            num_noisy_tokens=latent_tools.target_shape.token_count(),
            num_new_tokens=tokens.shape[1],
            batch_size=tokens.shape[0],
            device=self.latent.device,
            dtype=self.latent.dtype,
        )
        return LatentState(
            latent=torch.cat([latent_state.latent, torch.zeros_like(tokens)], dim=1),
            denoise_mask=DenoiseMask(torch.cat([latent_state.denoise_mask.tensor, denoise_mask], dim=1)),
            positions=torch.cat([latent_state.positions, positions], dim=2),
            clean_latent=torch.cat([latent_state.clean_latent, tokens], dim=1),
            attention_mask=attention_mask,
            keyframes_mask=extend_keyframes_mask(latent_state, tokens.shape[1], marked=False),
            generated_keyframe_layout=latent_state.generated_keyframe_layout,
            generated_keyframes=latent_state.generated_keyframes,
            frozen=latent_state.frozen,
        )


@dataclass(frozen=True)
class ReferenceStill:
    """A reference picture as uint8 ``(1, 3, H, W)``. The scene is always the last slot.

    ``source_size`` is the ``(width, height)`` of the file before the load shrank it.
    """

    pixels: torch.Tensor
    is_scene: bool
    source_size: tuple[int, int]


VideoEncode = Callable[[torch.Tensor], torch.Tensor]


def video_reference_items(
    stills: Sequence[ReferenceStill],
    *,
    slots: SlotEmbedding,
    encode: VideoEncode,
    height: int,
    width: int,
    dtype: torch.dtype,
    device: torch.device,
) -> list[ConditioningItem]:
    """Encode every still at the stage canvas and place it in its slot."""
    if not 1 <= len(stills) <= MAX_SUBJECTS + 1:
        raise ValueError(f"MSR takes 1 to {MAX_SUBJECTS + 1} reference images, got {len(stills)}")
    items: list[ConditioningItem] = []
    for index, still in enumerate(stills):
        fitted = fit_reference(
            still.pixels.to(device=device).to(torch.float32) / 255.0,
            height,
            width,
            is_scene=still.is_scene,
            source_size=still.source_size,
        )
        clip = (fitted * 2.0 - 1.0).unsqueeze(2).expand(-1, -1, REFERENCE_FRAMES, -1, -1).to(dtype=dtype)
        latent = encode(clip.contiguous())
        embedding = slots.embed(index + 1, latent.device, latent.dtype)
        if embedding.numel() != latent.shape[1]:
            raise ValueError(
                f"Slot embedding size {embedding.numel()} does not match the {latent.shape[1]} latent channels"
            )
        items.append(MsrVideoReference(latent + embedding.view(1, -1, 1, 1, 1), slot_frame_offset(index, len(stills))))
    return items


def _audio_positions(token_count: int, device: torch.device) -> tuple[AudioPatchifier, torch.Tensor]:
    patchifier = AudioPatchifier(patch_size=1)
    positions = patchifier.get_patch_grid_bounds(
        output_shape=AudioLatentShape(batch=1, channels=8, frames=token_count, mel_bins=16), device=device
    )
    return patchifier, positions.to(dtype=torch.float32)


def max_slot_tokens(slot_seconds: float, device: torch.device) -> int:
    """How many audio tokens fit in one slot window."""
    probe = 8 + int(slot_seconds * 100)
    _, positions = _audio_positions(probe, device)
    return max(1, int((positions[0, 0, :, 1] <= slot_seconds + 1e-6).sum().item()))


def audio_reference_items(
    clips: dict[int, torch.Tensor],
    *,
    checkpoint: MsrCheckpoint,
    image_slot_count: int,
    device: torch.device,
) -> list[AudioConditionByReferenceLatent]:
    """``clips`` maps a 1-based slot to an audio VAE latent ``(1, C, T, F)``.

    A clip longer than its window loses its tail. A slot without a clip stays empty, and the
    later windows do not move up.
    """
    if not clips:
        return []
    limit = max_slot_tokens(checkpoint.audio_slot_seconds, device)
    items: list[AudioConditionByReferenceLatent] = []
    for slot in sorted(clips):
        if not 1 <= slot <= image_slot_count:
            raise ValueError(f"Audio reference {slot} has no matching image slot")
        latent = clips[slot]
        if latent.ndim != 4 or latent.shape[0] != 1 or latent.shape[2] < 1:
            raise ValueError(f"Audio reference {slot} must be one non-empty clip shaped (1, C, T, F)")
        batch, channels, frames, mel_bins = latent.shape
        tokens = latent.permute(0, 2, 1, 3).reshape(batch, frames, channels * mel_bins)[:, :limit]
        embedding = checkpoint.audio_slots.embed(slot, tokens.device, tokens.dtype)
        if embedding.numel() != tokens.shape[-1]:
            raise ValueError(
                f"Audio slot embedding size {embedding.numel()} does not match the {tokens.shape[-1]} token channels"
            )
        _, local = _audio_positions(tokens.shape[1], device)
        slot_end = -((image_slot_count - slot) * checkpoint.audio_slot_seconds) - checkpoint.audio_end_margin_seconds
        positions = local + (slot_end - local[:, :, -1, 1])[:, :, None, None]
        items.append(AudioConditionByReferenceLatent(tokens + embedding.view(1, 1, -1), positions, strength=1.0))
    return items
