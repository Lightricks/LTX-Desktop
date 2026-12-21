"""Prompt Relay: tie each part of a script to its own span of the clip.

The prompt is one global text, then local texts. Each local text is a segment that covers an
equal share of the latent frames. A target token attends to a segment's text with full weight
inside the segment and with a falling weight outside it. The weight is an additive bias on the
text cross-attention scores, given to the transformer as ``Modality.context_mask``.

This follows kijai/ComfyUI-PromptRelay (paper: Prompt Relay, Gordon Chen). It differs in two
places on purpose. Token columns come from the real left-padded layout of the text encoder
context. Reference tokens are never biased, so the references see the whole text.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from inference.msr.msr_pipeline_protocol import MsrInputError
from inference.msr.script_segments import SEGMENT_SEPARATOR, segment_seconds, split_segments

__all__ = ["SEGMENT_SEPARATOR", "segment_seconds", "split_segments"]

DEFAULT_EPSILON = 1e-3


class TextTokenizer(Protocol):
    """The part of ``LTXGemmaTokenizer`` this module reads."""

    max_length: int

    def tokenize_with_weights(self, text: str, return_word_ids: bool = False) -> dict[str, list[tuple[int, int]]]: ...


@dataclass(frozen=True)
class RelaySegment:
    columns: tuple[int, int]
    """Context columns ``[start, end)`` that hold this segment's text."""
    midpoint: float
    window: float


@dataclass(frozen=True)
class RelayPlan:
    prompt: str
    segments: tuple[RelaySegment, ...]
    sigma: float


def joined_prompt(global_prompt: str, segments: Sequence[str]) -> str:
    return global_prompt + "".join(" " + segment for segment in segments)


def msr_prompt(descriptions: str, script: str) -> str:
    """The one text the encoder reads for a run: the descriptions, then every script segment."""
    return joined_prompt(descriptions.strip(), split_segments(script))


def _real_length(tokenizer: TextTokenizer, text: str) -> int:
    return sum(int(attn) for _, attn in tokenizer.tokenize_with_weights(text)["gemma"])


_PROMPT_TOO_LONG = "The prompt is too long. Shorten the descriptions or the script."


def check_prompt_length(tokenizer: TextTokenizer, descriptions: str, script: str) -> None:
    """Raise ``ValueError`` when the encoder would drop the end of the script.

    The tokenizer keeps only the first ``max_length`` tokens, and Prompt Relay needs one spare.
    """
    if _real_length(tokenizer, msr_prompt(descriptions, script)) >= tokenizer.max_length:
        raise MsrInputError(_PROMPT_TOO_LONG)


def weighted_segment_lengths(
    seconds: Sequence[float | None], latent_frames: int, clip_seconds: float | None = None
) -> list[int]:
    """Latent frames for each segment, in proportion to its length tag.

    The segments with no tag share the part of ``clip_seconds`` that the tags leave. With no
    clip length, or nothing left, each gets the average length of the tagged ones. The shares
    always add up to ``latent_frames``, and each gets at least one frame. Raises ``ValueError``
    when there are more segments than frames.
    """
    given = [s for s in seconds if s is not None]
    if not given:
        return segment_lengths(len(seconds), latent_frames)
    _require_a_frame_per_shot(len(seconds), latent_frames)
    untagged = len(seconds) - len(given)
    left = (clip_seconds or 0.0) - sum(given)
    fill = left / untagged if untagged and left > 0 else sum(given) / len(given)
    weights = [s if s is not None else fill for s in seconds]
    total = sum(weights)
    exact = [w / total * latent_frames for w in weights]
    lengths = [int(x) for x in exact]
    # Largest remainder, so the shares add up exactly.
    for index in sorted(range(len(exact)), key=lambda i: exact[i] - lengths[i], reverse=True):
        if sum(lengths) >= latent_frames:
            break
        lengths[index] += 1
    for index, length in enumerate(lengths):
        if length == 0:
            donor = max(range(len(lengths)), key=lambda i: lengths[i])
            lengths[donor] -= 1
            lengths[index] = 1
    return lengths


def _require_a_frame_per_shot(segment_count: int, latent_frames: int) -> None:
    if segment_count > latent_frames:
        raise MsrInputError(
            f"The script has {segment_count} shots, but this clip has room for {latent_frames}. "
            "Use fewer shots or a longer clip."
        )


def segment_lengths(segment_count: int, latent_frames: int) -> list[int]:
    """Equal shares by ceiling division, the last cut to fit, as the authors' node splits them.

    When that would leave a shot no frame (5 shots over 16 frames gives 4, 4, 4, 4, 0), the
    quotient and the remainder are spread instead: the first shots get one frame more.
    Raises ``ValueError`` when there are more shots than frames.
    """
    _require_a_frame_per_shot(segment_count, latent_frames)
    step = -(-latent_frames // segment_count)
    if step * (segment_count - 1) < latent_frames:
        lengths: list[int] = []
        cursor = 0
        for _ in range(segment_count):
            end = min(cursor + step, latent_frames)
            lengths.append(end - cursor)
            cursor = end
        return lengths
    quotient, remainder = divmod(latent_frames, segment_count)
    return [quotient + (1 if index < remainder else 0) for index in range(segment_count)]


def plan_relay(
    tokenizer: TextTokenizer,
    global_prompt: str,
    segments: Sequence[str],
    *,
    latent_frames: int,
    epsilon: float = DEFAULT_EPSILON,
    min_segments: int = 2,
    seconds: Sequence[float | None] | None = None,
    clip_seconds: float | None = None,
) -> RelayPlan | None:
    """Plan the relay, or ``None`` when there are fewer than ``min_segments`` segments.

    One segment covers the whole clip. The bias then only dims the script for the first and
    last two latent frames. The authors' node does that; ``min_segments=1`` reproduces it.
    """
    if not segments or len(segments) < min_segments:
        return None
    if not 0.0 < epsilon < 1.0:
        raise ValueError(f"epsilon must be between 0 and 1, got {epsilon}")
    total = _real_length(tokenizer, joined_prompt(global_prompt, segments))
    if total >= tokenizer.max_length:
        raise MsrInputError(_PROMPT_TOO_LONG)
    pad = tokenizer.max_length - total

    lengths = (
        weighted_segment_lengths(seconds, latent_frames, clip_seconds)
        if seconds is not None and len(seconds) == len(segments)
        else segment_lengths(len(segments), latent_frames)
    )
    planned: list[RelaySegment] = []
    previous = _real_length(tokenizer, global_prompt)
    built = global_prompt
    cursor = 0
    for text, length in zip(segments, lengths, strict=True):
        built += " " + text
        current = _real_length(tokenizer, built)
        if current <= previous:
            raise MsrInputError(f"A script shot produced no text tokens: {text!r}")
        if length > 0:
            planned.append(
                RelaySegment(
                    columns=(pad + previous, pad + current),
                    midpoint=float((2 * cursor + length) // 2),
                    window=float(max(length // 2 - 2, 0)),
                )
            )
        cursor += length
        previous = current
    return RelayPlan(
        prompt=joined_prompt(global_prompt, segments),
        segments=tuple(planned),
        sigma=1.0 / math.log(1.0 / epsilon),
    )


def _frame_cost(plan: RelayPlan, frame_positions: torch.Tensor, context_length: int) -> torch.Tensor:
    """``(len(frame_positions), context_length)`` penalty, zero outside segment columns."""
    cost = torch.zeros(frame_positions.shape[0], context_length, dtype=torch.float32, device=frame_positions.device)
    for segment in plan.segments:
        distance = (frame_positions - segment.midpoint).abs()
        penalty = torch.relu(distance - segment.window).square() / (2.0 * plan.sigma**2)
        start, end = segment.columns
        cost[:, start:end] = penalty[:, None]
    return cost


def video_context_mask(
    plan: RelayPlan,
    *,
    latent_frames: int,
    tokens_per_frame: int,
    total_tokens: int,
    context_length: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """``(1, total_tokens, context_length)`` additive mask. Target tokens come first."""
    frames = torch.arange(latent_frames, dtype=torch.float32, device=device)
    per_frame = -_frame_cost(plan, frames, context_length)
    target = per_frame.repeat_interleave(tokens_per_frame, dim=0)
    return _pad_rows(target, total_tokens).to(dtype).unsqueeze(0)


def audio_context_mask(
    plan: RelayPlan,
    *,
    latent_frames: int,
    target_tokens: int,
    total_tokens: int,
    context_length: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """``(1, total_tokens, context_length)``. Target audio is spread over the video frames."""
    frames = torch.arange(target_tokens, dtype=torch.float32, device=device) * latent_frames / target_tokens
    target = -_frame_cost(plan, frames, context_length)
    return _pad_rows(target, total_tokens).to(dtype).unsqueeze(0)


def _pad_rows(target: torch.Tensor, total_tokens: int) -> torch.Tensor:
    if total_tokens < target.shape[0]:
        raise ValueError(f"The sequence has {total_tokens} tokens, fewer than its {target.shape[0]} target tokens")
    padding = target.new_zeros(total_tokens - target.shape[0], target.shape[1])
    return torch.cat([target, padding], dim=0)
