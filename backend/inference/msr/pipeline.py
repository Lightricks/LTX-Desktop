"""Two-stage Multiple Subject Reference (MSR) generation on the IC-LoRA pipeline.

The recipe is the sample ComfyUI workflow of the LoRA authors. Stage 1 runs at half the output
size, stage 2 upsamples by 2x and refines. Both stages keep the LoRA and re-add every
reference at their own canvas. Sampling is ancestral Euler, and Prompt Relay biases the text
cross-attention when the script has more than one segment.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import torch
from PIL import Image, ImageOps

from ltx_core.conditioning import ConditioningItem
from ltx_core.model.audio_vae import AudioEncoder
from ltx_core.model.audio_vae import encode_audio as vae_encode_audio
from ltx_core.model.transformer import X0Model
from ltx_core.model.video_vae import VideoEncoder
from ltx_core.text_encoders.gemma import GemmaAssets
from ltx_core.text_encoders.gemma.encoders.base_encoder import build_gemma_tokenizer
from ltx_core.types import LatentState, VideoPixelShape
from ltx_pipelines.chunks import (
    Chunk,
    PlaybackSegment,
    decode_chunks,
    denoise_chunks,
    generate_uniform_chunks,
    replace_audio_conditionings,
    replace_video_conditionings,
    spatially_upsample_chunks,
)
from ltx_pipelines.chunks.state import MakeVideoConditionings
from ltx_pipelines.distilled import ancestral_sampler_kwargs
from ltx_pipelines.ic_lora import ICLoraPipeline, ICLoraStageConfig
from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES
from ltx_pipelines.utils.denoisers import SimpleDenoiser
from ltx_pipelines.utils.helpers import modality_from_latent_state
from ltx_pipelines.utils.media_io import decode_audio_from_file
from ltx_pipelines.utils.model_paths import ModelPaths
from ltx_pipelines.utils.types import DenoisedLatentResult, VideoAudio

from inference.audio_channels import stereo_waveform
from inference.ic_lora_pipeline.tiled_ic_lora_pipeline import encode_tiling_for_canvas
from inference.msr.checkpoint import MsrCheckpoint
from inference.msr.msr_pipeline_protocol import REFERENCE_FRAMES, MsrInputError, MsrInputs
from inference.msr.conditioning import (
    MAX_AUDIO_REFERENCES,
    MAX_SUBJECTS,
    ReferenceStill,
    audio_reference_items,
    video_reference_items,
)
from inference.msr.prompt_relay import (
    RelayPlan,
    TextTokenizer,
    audio_context_mask,
    msr_prompt,
    plan_relay,
    segment_seconds,
    split_segments,
    video_context_mask,
)

logger = logging.getLogger(__name__)

# Stage 2 enters lower than the stock distilled refiner (0.909) so it keeps more of stage 1.
MSR_STAGE_2_SIGMAS = (0.85, 0.725, 0.4219, 0.0)
MSR_STAGES = (
    ICLoraStageConfig(resolution_divisor=2, apply_ic_lora=True, sigmas=tuple(DISTILLED_SIGMA_VALUES)),
    ICLoraStageConfig(resolution_divisor=1, apply_ic_lora=True, sigmas=MSR_STAGE_2_SIGMAS),
)


def load_tokenizer(text_encoder_path: str) -> TextTokenizer:
    """The text encoder's tokenizer. Reads the tokenizer files, not the weights."""
    return build_gemma_tokenizer(GemmaAssets.load(text_encoder_path))


def load_still(path: str, *, is_scene: bool, width: int, height: int, label: str = "A reference image") -> ReferenceStill:
    """Read an image as uint8 ``(1, 3, H, W)``. Transparent pixels become white.

    A picture larger than the ``width`` x ``height`` output is shrunk until it just covers it.
    Every stage fits the still to a canvas no larger than the output, so no detail is lost, and
    a resident pipeline never holds a full-size import (CWE-770).
    Raises :class:`MsrInputError` naming ``label`` when the file is missing or not an image.
    """
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGBA")
    except FileNotFoundError as exc:
        raise MsrInputError(f"{label} is missing: {Path(path).name}") from exc
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        # UnidentifiedImageError is an OSError; a truncated file raises OSError or ValueError.
        raise MsrInputError(f"{label} could not be read as an image: {Path(path).name}") from exc
    source_size = image.size
    background = Image.new("RGBA", image.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(background, image).convert("RGB")
    del image, background
    scale = max(width / rgb.width, height / rgb.height)
    if scale < 1:
        rgb = rgb.resize(
            (math.ceil(rgb.width * scale), math.ceil(rgb.height * scale)), Image.Resampling.LANCZOS
        )
    data = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8).view(rgb.height, rgb.width, 3)
    return ReferenceStill(data.permute(2, 0, 1).unsqueeze(0), is_scene=is_scene, source_size=source_size)



def relay_clip_seconds(request: MsrInputs, num_frames: int, frame_rate: float) -> float:
    """The clip length the untagged shots share: the requested one, else the frame grid's span.

    ``num_frames / frame_rate`` is not it: 241 frames at 24 fps is 10.04 s for a 10 s request,
    so ``[6s] A | [4s] B | C`` would give the last shot only the 0.04 s residue.
    """
    if request.clip_seconds is not None:
        return request.clip_seconds
    return (num_frames - 1) / frame_rate

class RelayDenoiser(SimpleDenoiser):
    """``SimpleDenoiser`` that hands Prompt Relay masks to the transformer as ``context_mask``."""

    def __init__(
        self,
        plan: RelayPlan | None,
        *,
        latent_frames: int,
        tokens_per_frame: int,
        audio_ref_tokens: int,
    ) -> None:
        self._plan = plan
        self._frames = latent_frames
        self._tpf = tokens_per_frame
        self._audio_ref_tokens = audio_ref_tokens
        self._masks: dict[tuple[str, int, int], torch.Tensor] = {}

    def _video_mask(self, state: LatentState, context: torch.Tensor) -> torch.Tensor | None:
        if self._plan is None:
            return None
        key = ("video", state.latent.shape[1], context.shape[1])
        if key not in self._masks:
            self._masks[key] = video_context_mask(
                self._plan,
                latent_frames=self._frames,
                tokens_per_frame=self._tpf,
                total_tokens=state.latent.shape[1],
                context_length=context.shape[1],
                dtype=state.latent.dtype,
                device=state.latent.device,
            )
        return self._masks[key]

    def _audio_mask(self, state: LatentState, context: torch.Tensor) -> torch.Tensor | None:
        if self._plan is None:
            return None
        key = ("audio", state.latent.shape[1], context.shape[1])
        if key not in self._masks:
            self._masks[key] = audio_context_mask(
                self._plan,
                latent_frames=self._frames,
                target_tokens=state.latent.shape[1] - self._audio_ref_tokens,
                total_tokens=state.latent.shape[1],
                context_length=context.shape[1],
                dtype=state.latent.dtype,
                device=state.latent.device,
            )
        return self._masks[key]

    def __call__(
        self,
        transformer: X0Model,
        video_state: LatentState | None,
        audio_state: LatentState | None,
        sigmas: torch.Tensor,
        step_index: int,
        v_context: torch.Tensor | None = None,
        a_context: torch.Tensor | None = None,
    ) -> VideoAudio[DenoisedLatentResult]:
        sigma = sigmas[step_index]
        if (video_state is not None and v_context is None) or (audio_state is not None and a_context is None):
            raise ValueError("A context is required for every modality that has a state")
        video = audio = None
        if video_state is not None and v_context is not None:
            video = modality_from_latent_state(video_state, v_context, sigma.expand(video_state.latent.shape[0]))
            video = replace(video, context_mask=self._video_mask(video_state, v_context))
        if audio_state is not None and a_context is not None:
            audio = modality_from_latent_state(audio_state, a_context, sigma.expand(audio_state.latent.shape[0]))
            audio = replace(audio, context_mask=self._audio_mask(audio_state, a_context))
        denoised_video, denoised_audio = transformer(video=video, audio=audio, perturbations=None)
        return VideoAudio(
            DenoisedLatentResult.result_or_none(denoised=denoised_video),
            DenoisedLatentResult.result_or_none(denoised=denoised_audio),
        )


class MsrPipeline(ICLoraPipeline):
    """``ICLoraPipeline`` with MSR conditioning in place of a reference video."""

    def __init__(self, *, model_paths: ModelPaths, checkpoint: MsrCheckpoint, **kwargs: Any) -> None:
        super().__init__(model_paths=model_paths, stages=MSR_STAGES, **kwargs)
        self._msr = checkpoint
        # None in LTX API text-encoding mode. Prompt Relay then stays off: the API context
        # layout is not the local left-padded Gemma layout the relay columns assume.
        self._text_encoder_path = model_paths.text_encoder_path

    def _build_video_conditionings(self, stills: Sequence[ReferenceStill]) -> MakeVideoConditionings:
        def make(chunk: Chunk) -> list[ConditioningItem]:
            if chunk.video is None:
                return []
            height = int(chunk.video.shape[-2]) * 32
            width = int(chunk.video.shape[-1]) * 32
            dtype, device = chunk.video.dtype, chunk.video.device
            tiling = encode_tiling_for_canvas(height, width, REFERENCE_FRAMES, 1)

            def encode(encoder: VideoEncoder) -> list[ConditioningItem]:
                def run(clip: torch.Tensor) -> torch.Tensor:
                    return encoder.tiled_encode(clip, tiling) if tiling is not None else encoder(clip)

                return video_reference_items(
                    stills,
                    slots=self._msr.image_slots,
                    encode=run,
                    height=height,
                    width=width,
                    dtype=dtype,
                    device=device,
                )

            return self.image_conditioner(encode)

        return make

    def _encode_audio_refs(self, paths: dict[int, str]) -> dict[int, torch.Tensor]:
        latents: dict[int, torch.Tensor] = {}
        for slot, path in sorted(paths.items()):
            label = f"The voice clip of Image {slot}"
            try:
                source = decode_audio_from_file(path, self.device, 0.0, self._msr.audio_slot_seconds)
            except FileNotFoundError as exc:
                raise MsrInputError(f"{label} is missing: {Path(path).name}") from exc
            except (OSError, ValueError) as exc:
                # PyAV's decode errors are OSError subclasses (InvalidDataError also a ValueError).
                raise MsrInputError(f"{label} could not be read as audio: {Path(path).name}") from exc
            if source is None:
                raise MsrInputError(f"{label} has no audio stream")
            # The audio VAE is stereo: a mono voice memo otherwise fails the run with CAPABILITY_FAILED.
            source = replace(source, waveform=stereo_waveform(source.waveform))
            latents[slot] = self.audio_conditioner(lambda enc, src=source: vae_encode_audio(src, cast(AudioEncoder, enc), None))
        return latents

    def _relay_plan(self, request: MsrInputs, latent_frames: int, clip_seconds: float) -> RelayPlan | None:
        if self._text_encoder_path is None:
            if len(split_segments(request.script)) >= request.relay_min_segments:
                logger.warning("[msr] prompt relay is off: no local text encoder")
            return None
        return plan_relay(
            load_tokenizer(self._text_encoder_path),
            request.descriptions.strip(),
            split_segments(request.script),
            latent_frames=latent_frames,
            min_segments=request.relay_min_segments,
            seconds=segment_seconds(request.script),
            clip_seconds=clip_seconds,
        )

    def stream_msr(
        self,
        request: MsrInputs,
        *,
        seed: int,
        height: int,
        width: int,
        num_frames: int,
        frame_rate: float,
        tiling_config: Any,
    ) -> tuple[Iterator[PlaybackSegment], int, Any]:
        """Run both stages. Returns the playback stream, the frame count and the decode tiling."""
        if not 1 <= len(request.subjects) <= MAX_SUBJECTS:
            raise ValueError(f"MSR takes 1 to {MAX_SUBJECTS} subjects, got {len(request.subjects)}")
        if len(request.audio_refs) > MAX_AUDIO_REFERENCES:
            raise ValueError(f"MSR takes at most {MAX_AUDIO_REFERENCES} voice clips, got {len(request.audio_refs)}")
        for slot in request.audio_refs:
            if not 1 <= slot <= len(request.subjects):
                raise ValueError(f"An audio reference needs its subject image, got audio {slot}")
        if not Path(request.subjects[0]).exists():
            raise MsrInputError(f"Image 1 is missing: {Path(request.subjects[0]).name}")

        script = split_segments(request.script)
        if not script:
            raise MsrInputError("The script is empty")
        prompt = msr_prompt(request.descriptions, request.script)

        stage_1_sigmas = torch.tensor(MSR_STAGES[0].sigmas)
        stage_2_sigmas = torch.tensor(MSR_STAGES[1].sigmas)
        ctx = self._prepare_run(
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            images=[],
            video_conditioning=[],
            enhance_prompt=False,
            enhance_static_cache=False,
            vae_dtype=None,
            tiling_config=tiling_config,
            conditioning_attention_strength=1.0,
            skip_stage_2=False,
            conditioning_attention_mask=None,
            stage_1_sigmas=stage_1_sigmas,
            stage_2_sigmas=stage_2_sigmas,
            color_space=None,
        )
        latent_frames = (ctx.num_frames - 1) // 8 + 1
        plan = self._relay_plan(request, latent_frames, relay_clip_seconds(request, ctx.num_frames, frame_rate))
        if plan is not None:
            logger.info(
                "[msr] prompt relay: %d segments over %d latent frames, shot lengths %s",
                len(plan.segments),
                latent_frames,
                segment_seconds(request.script),
            )

        stills = [
            load_still(path, is_scene=False, width=ctx.width, height=ctx.height, label=f"Image {index}")
            for index, path in enumerate(request.subjects, start=1)
        ]
        if request.scene is not None:
            stills.append(load_still(request.scene, is_scene=True, width=ctx.width, height=ctx.height, label="The scene"))
        slot_count = len(stills)

        audio_latents = self._encode_audio_refs(request.audio_refs)
        audio_items = audio_reference_items(
            audio_latents, checkpoint=self._msr, image_slot_count=slot_count, device=self.device
        )
        audio_ref_tokens = sum(int(item.patchified.shape[1]) for item in audio_items)

        def audio_factory(_chunk: Chunk) -> list[ConditioningItem]:
            return list(audio_items)

        chunks: Iterator[Chunk] = generate_uniform_chunks(
            target=VideoPixelShape(
                batch=1,
                frames=ctx.num_frames,
                height=ctx.height // MSR_STAGES[0].resolution_divisor,
                width=ctx.width // MSR_STAGES[0].resolution_divisor,
                fps=ctx.frame_rate,
            ),
            context=VideoAudio(video=ctx.video_context, audio=ctx.audio_context),
            device=self.device,
            dtype=ctx.dtype,
            config=ctx.chunk_config,
            video_scale_factors=self._diffusion_stage.video_scale_factors,
            audio_latent=None,
            generated_keyframes=0,
        )

        for index, stage_config in enumerate(ctx.active_stages):
            if index > 0:
                chunks = spatially_upsample_chunks(chunks, self.upsampler)
            chunks = replace_video_conditionings(chunks, self._build_video_conditionings(stills))
            chunks = replace_audio_conditionings(chunks, audio_factory)
            sigmas = torch.tensor(stage_config.sigmas, dtype=torch.float32, device=self.device)
            stage_height = ctx.height // stage_config.resolution_divisor
            stage_width = ctx.width // stage_config.resolution_divisor
            logger.info("[msr] stage %d/%d: %dx%d", index + 1, len(ctx.active_stages), stage_width, stage_height)
            chunks = denoise_chunks(
                chunks,
                self._diffusion_stage.with_loras(self._loras),
                sigmas=sigmas,
                noiser=ctx.noiser,
                fps=ctx.frame_rate,
                denoiser=RelayDenoiser(
                    plan,
                    latent_frames=latent_frames,
                    tokens_per_frame=(stage_height // 32) * (stage_width // 32),
                    audio_ref_tokens=audio_ref_tokens,
                ),
                **ancestral_sampler_kwargs(seed, ctx.dtype, noise_seed_offset=index),
            )

        def decoded() -> Iterator[PlaybackSegment]:
            yield from decode_chunks(
                chunks,
                self.video_decoder,
                self.audio_decoder,
                fps=ctx.frame_rate,
                tiling_config=ctx.tiling_config,
                generator=ctx.generator,
                dtype=ctx.vae_dtype,
                keyframes=False,
            )

        return decoded(), ctx.num_frames, ctx.tiling_config

