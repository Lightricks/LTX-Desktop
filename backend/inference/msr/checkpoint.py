"""Slot embeddings and training metadata stored inside the Licon MSR LoRA file.

The LoRA file carries two small Fourier-MLP tensors sets next to the LoRA weights. The LoRA
loader ignores them. MSR needs both: one marks which reference image a token belongs to, the
other marks which speaker a reference audio token belongs to.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from ltx_core.loader.checkpoint import CheckpointReader

_IMAGE_PREFIXES = ("diffusion_model.reference_slot_embedding.", "reference_slot_embedding.")
_AUDIO_PREFIXES = ("diffusion_model.reference_audio_slot_embedding.", "reference_audio_slot_embedding.")
_REQUIRED_TENSORS = ("frequencies", "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias")

# The slot id is divided by this before the Fourier features are built. It is part of the
# checkpoint's training recipe, not a tunable.
_SLOT_ID_SCALE = 16.0

_EXPECTED_METADATA = {
    "reference_token_order": "prepend",
    "reference_slot_time_offsets": "pic1_based_negative_time",
    "reference_audio_conditioning": "id_lora_clean_negative_rope",
    "reference_audio_token_order": "pic1_to_picN_then_target",
    "reference_audio_rope_layout": "absolute_image_slot_windows",
    "reference_audio_overflow_mode": "truncate",
}
_TRUE_VALUES = {"1", "true", "yes", "on"}

# The file is user-visible and large (about 2 GB). Only the header and the small slot tensors
# are read, so a damaged or hostile header cannot allocate more than this cap per tensor (CWE-770).
_MAX_TENSOR_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class SlotEmbedding:
    """Fourier features of the slot id, then a two-layer MLP with SiLU."""

    frequencies: torch.Tensor
    weight_in: torch.Tensor
    bias_in: torch.Tensor
    weight_out: torch.Tensor
    bias_out: torch.Tensor

    @property
    def dim(self) -> int:
        return int(self.bias_out.numel())

    def embed(self, slot_id: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """The ``(dim,)`` vector for slot ``slot_id``, counted from 1."""
        frequencies = self.frequencies.to(device=device, dtype=torch.float32)
        scaled = torch.tensor(float(slot_id), device=device, dtype=torch.float32) / _SLOT_ID_SCALE
        phases = scaled * frequencies
        features = torch.cat((scaled.reshape(1), torch.sin(phases), torch.cos(phases)))
        hidden = F.silu(
            F.linear(features, self.weight_in.to(device, torch.float32), self.bias_in.to(device, torch.float32))
        )
        out = F.linear(hidden, self.weight_out.to(device, torch.float32), self.bias_out.to(device, torch.float32))
        return out.to(dtype=dtype)


@dataclass(frozen=True)
class MsrCheckpoint:
    image_slots: SlotEmbedding
    audio_slots: SlotEmbedding
    audio_slot_seconds: float
    audio_end_margin_seconds: float


def _slot_embedding(state: dict[str, torch.Tensor], label: str) -> SlotEmbedding:
    missing = [name for name in _REQUIRED_TENSORS if name not in state]
    if missing:
        raise ValueError(f"The MSR LoRA has no complete {label} slot embedding. Missing: {', '.join(missing)}")
    frequencies = state["frequencies"]
    weight_in, bias_in = state["net.0.weight"], state["net.0.bias"]
    weight_out, bias_out = state["net.2.weight"], state["net.2.bias"]
    if frequencies.ndim != 1 or weight_in.ndim != 2 or weight_in.shape[1] != 1 + 2 * frequencies.numel():
        raise ValueError(f"Invalid {label} slot embedding input shape")
    if bias_in.shape != weight_in.shape[:1] or weight_out.ndim != 2 or weight_out.shape[1] != weight_in.shape[0]:
        raise ValueError(f"Invalid {label} slot embedding hidden shape")
    if bias_out.shape != weight_out.shape[:1]:
        raise ValueError(f"Invalid {label} slot embedding output shape")
    return SlotEmbedding(frequencies, weight_in, bias_in, weight_out, bias_out)


def _metadata_float(metadata: dict[str, str], key: str, default: float) -> float:
    try:
        return float(metadata.get(key, default))
    except ValueError as exc:
        raise ValueError(f"Invalid numeric MSR LoRA metadata {key}={metadata.get(key)!r}") from exc


def validate_msr_metadata(metadata: dict[str, str]) -> tuple[float, float]:
    """Check the training recipe this code implements. Returns slot seconds and end margin."""
    for key, expected in _EXPECTED_METADATA.items():
        actual = metadata.get(key)
        if actual is None:
            raise ValueError(f"The MSR LoRA is missing the metadata key {key}")
        if actual.strip() != expected:
            raise ValueError(f"Unsupported MSR LoRA metadata {key}={actual!r}, expected {expected!r}")
    for key in (
        "reference_audio_sparse_slots",
        "reference_slot_embedding_enabled",
        "reference_audio_slot_embedding_enabled",
    ):
        if metadata.get(key, "").strip().lower() not in _TRUE_VALUES:
            raise ValueError(f"The MSR LoRA does not declare {key}")
    slot_seconds = _metadata_float(metadata, "reference_audio_slot_duration_seconds", 5.0)
    end_margin = _metadata_float(metadata, "reference_audio_end_margin_seconds", 0.04)
    if slot_seconds <= 0 or end_margin <= 0:
        raise ValueError("The MSR audio slot duration and end margin must be positive")
    return slot_seconds, end_margin


def _read_slot_tensors(path: str | Path) -> tuple[dict[str, str], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    image_state: dict[str, torch.Tensor] = {}
    audio_state: dict[str, torch.Tensor] = {}
    with CheckpointReader.open([Path(path)]) as reader:
        # The reader JSON-decodes metadata values; the recipe checks compare the stored text.
        metadata = {key: str(value) for key, value in reader.read_checkpoint_metadata().items()}
        sources, shapes = reader.scan()
        for name, source in sources.items():
            for prefixes, state in ((_IMAGE_PREFIXES, image_state), (_AUDIO_PREFIXES, audio_state)):
                for prefix in prefixes:
                    if name.startswith(prefix):
                        shape, dtype = shapes[name]
                        if not dtype.is_floating_point:
                            raise ValueError(f"Unsupported slot embedding dtype {dtype}")
                        if shape.numel() * dtype.itemsize > _MAX_TENSOR_BYTES:
                            raise ValueError(f"The MSR LoRA slot tensor {name} is too large")
                        state[name[len(prefix) :]] = reader.read(source, name)
    return metadata, image_state, audio_state


def load_msr_checkpoint(path: str | Path) -> MsrCheckpoint:
    metadata, image_state, audio_state = _read_slot_tensors(path)
    slot_seconds, end_margin = validate_msr_metadata(metadata)
    return MsrCheckpoint(
        image_slots=_slot_embedding(image_state, "image"),
        audio_slots=_slot_embedding(audio_state, "audio"),
        audio_slot_seconds=slot_seconds,
        audio_end_margin_seconds=end_margin,
    )
