"""LTX Multiple Subject Reference (MSR) pipeline wrapper."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from inference.common import auto_tiling_config, build_model_paths
from inference.device import device_supports_fp8
from inference.ic_lora_pipeline.ic_lora_inference import InferenceResult, encode_result
from inference.msr.msr_pipeline_protocol import MsrInputs
from inference.phase_log import measured_gpu_phase

if TYPE_CHECKING:
    from ltx_pipelines.utils.types import OffloadMode

    from inference.msr.pipeline import MsrPipeline

logger = logging.getLogger(__name__)


class LTXMsrPipeline:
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
    ) -> "LTXMsrPipeline":
        return LTXMsrPipeline(
            checkpoint_path=checkpoint_path,
            gemma_root=gemma_root,
            upsampler_path=upsampler_path,
            lora_path=lora_path,
            device=device,
            lora_strength=lora_strength,
            offload_mode=offload_mode,
            video_vae_path=video_vae_path,
            audio_vae_path=audio_vae_path,
            duration_head_path=duration_head_path,
        )

    def __init__(
        self,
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
    ) -> None:
        from ltx_core.loader import LoraPathStrengthAndSDOps
        from ltx_core.loader.sd_ops import LTXV_LORA_COMFY_RENAMING_MAP
        from ltx_core.quantization.fp8_cast import build_policy as build_fp8_cast_policy

        from inference.msr.checkpoint import load_msr_checkpoint
        from inference.msr.pipeline import MsrPipeline

        self._device = device
        self.pipeline: MsrPipeline = MsrPipeline(
            model_paths=build_model_paths(
                checkpoint_path,
                gemma_root,
                video_vae_path=video_vae_path,
                audio_vae_path=audio_vae_path,
                duration_head_path=duration_head_path,
            ),
            checkpoint=load_msr_checkpoint(lora_path),
            spatial_upsampler_path=upsampler_path,
            loras=[LoraPathStrengthAndSDOps(lora_path, lora_strength, LTXV_LORA_COMFY_RENAMING_MAP)],
            device=device,
            quantization=build_fp8_cast_policy(checkpoint_path) if device_supports_fp8(device) else None,
            offload_mode=offload_mode,
        )

    @torch.inference_mode()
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
        from inference.msr.pipeline import MSR_STAGES
        from inference.progress import track_denoising

        label = (
            f"{len(inputs.subjects)} subject(s), scene={inputs.scene is not None}, "
            f"voice clips={sorted(inputs.audio_refs)}, {width}x{height}, {num_frames} frames"
        )
        with (
            measured_gpu_phase(logger, label, device=self._device, prefix="[msr]"),
            track_denoising(sum(len(stage.sigmas) - 1 for stage in MSR_STAGES)),
        ):
            segments, frames, tiling = self.pipeline.stream_msr(
                inputs,
                seed=seed,
                height=height,
                width=width,
                num_frames=num_frames,
                frame_rate=frame_rate,
                tiling_config=auto_tiling_config(),
            )
            encode_result(
                InferenceResult(segments, frames, tiling, (segments,)),
                output_path=output_path,
                num_frames=frames,
                frame_rate=frame_rate,
                mute_audio=mute_audio,
                source_audio_path=None,
                streamed=False,
                device=self._device,
            )
