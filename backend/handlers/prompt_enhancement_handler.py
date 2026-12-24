"""Local, catalog-aware prompt enhancement handler."""

from __future__ import annotations

import logging
import random
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from threading import Lock, RLock
from typing import TYPE_CHECKING, Literal, cast

from _routes._errors import HTTPError
from api_types import (
    OfferingId,
    ConditioningType,
    EnhancePromptRequest,
    DescribeMsrReferencesRequest,
    DescribeMsrReferencesResponse,
    EnhanceMsrScriptRequest,
    EnhanceMsrScriptResponse,
    EnhancePromptResponse,
    IcLoraCatalogItem,
    ImagePreset,
    LoraEntry,
    LTXLocalModelId,
    LTXVideoGenAspectRatio,
    LTXVideoGenResolution,
    EnhanceProvider,
    PromptEnhancerStatusResponse,
    PromptProvenance,
)
from handlers.base import StateHandlerBase
from handlers.generation_handler import GenerationHandler
from handlers.pipelines_handler import PipelinesHandler
from handlers.prompt_enhancer_nag import nag_unavailable_reasons
from handlers.prompt_rewrite_helpers import (
    ic_lora_rewrite,
    reference_frame,
    video_role,
    writes_blank_prompt,
)
from handlers.resolved_generation_prompt import (
    PromptProvenanceLabel,
    ResolvedGenerationPrompt,
)
from handlers.text_handler import TextHandler
from runtime_config.custom_loras import custom_lora_prompt_guidance, read_custom_lora
from runtime_config.offerings import resolve_offering_local_model_id
from server_utils.media_validation import normalize_optional_path, validate_image_file
from services.analytics import resolution_for_provenance as shared_resolution_for_provenance
from services.analytics import prompt_provenance_label as shared_prompt_provenance_label
from services.analytics import LocalEnhancerName, prompt_enhancer_details
from services.interfaces import JSONValue
from services.features.ic_lora_recipes import ic_lora_skips_prompt_enhancement
from services.features.image.prompt_rewrite import ImagePromptRewrite
from services.features.video.job_common import UNNAMED_RECIPE, denoise_canvas_for
from services.features.video.reference_sheet import ensure_reference_sheet
from services.gemini_text_client import resolve_gemini_model
from inference.interrupt import is_cancel_exception
from services.assistant_models import LocalAssistantModels
from services.interfaces import LocalPromptEnhancer, PromptEnhancerPipeline
from services.llama_runtime import AssistantModelError
from services.prompt_enhancer_pipeline.qwen_prompt_enhancer_pipeline import QWEN_ENHANCE_MODEL
from services.lora_catalog import LoraCatalogProvider
from services.prompt_enhancement import (
    LoraPromptGuidance,
    build_audio_visual_caption_system_prompt,
    build_conditioning_system_prompt,
    build_image_edit_system_prompt,
    build_image_generation_system_prompt,
    build_keyframe_enhancement_system_prompt,
    build_lora_enhancement_system_prompt,
    build_msr_descriptions_system_prompt,
    enforce_trigger_placements,
)
from services.prompt_enhancement.msr_script import (
    assemble_framed_script,
    assemble_full_shots,
    build_msr_full_shots_system_prompt,
    build_msr_script_system_prompt,
    framings_by_shot,
    keep_wearing,
    msr_full_shots_request,
    msr_script_request,
    parse_full_shots,
    parse_shot_lines,
    full_shots_reply_start,
    script_reply_start,
)
from services.prompt_enhancement.msr_descriptions import origin_note, origin_role, parse_fill_reply
from services.prompt_enhancement.resolve_enhance_assets import MsrReferences
from services.prompt_enhancement.image_presets import build_image_preset_system_prompt
from services.prompt_enhancement.i2v_frames import (
    KeyframeStill,
    SceneFrame,
    VideoRole,
    reference_sheet_still,
    strip_panel_labels,
)
from services.prompt_enhancement.source_video import SourceVideo
from services.prompt_enhancement.video_frames import sampled_video_frames
from services.prompt_enhancer_pipeline.gemini_prompt_enhancer_pipeline import GeminiPromptEnhancerPipeline
from services.records import MediaError
from inference.device import get_device_type
from state.app_state_types import AppState

logger = logging.getLogger(__name__)

# A script of five or six shots with their dialogue runs near 700 tokens.
_MSR_SCRIPT_MAX_TOKENS = 1536

if TYPE_CHECKING:
    from runtime_config.runtime_config import RuntimeConfig

# Manual Enhance is exploratory — a redo should offer a different rewrite even when generation
# seeds are locked — so it always draws fresh here rather than going through
# StateHandlerBase._resolve_seed(). Automatic enhancement is the opposite case; see
# _automatic_enhancement_seed().
_MAX_ENHANCE_SEED = 2147483647

# What a local call runs on: a Gemma checkpoint folder, or the Qwen enhancer itself.
LocalSource = str | LocalPromptEnhancer


def local_enhancer_name(source: LocalSource | None) -> LocalEnhancerName | None:
    """The analytics name of a local source: a checkpoint folder is Gemma, else Qwen."""
    if source is None:
        return None
    return "gemma" if isinstance(source, str) else "qwen"


def _always_leased() -> AbstractContextManager[bool]:
    return nullcontext(True)


def _never_cancelled() -> None:
    return None


class PromptEnhancementHandler(StateHandlerBase):
    def __init__(
        self,
        state: AppState,
        lock: RLock,
        generation_handler: GenerationHandler,
        pipelines_handler: PipelinesHandler,
        text_handler: TextHandler,
        lora_catalog_provider: LoraCatalogProvider,
        prompt_enhancer_pipeline_class: type[PromptEnhancerPipeline],
        gemini_pipeline: GeminiPromptEnhancerPipeline,
        qwen_enhancer: LocalPromptEnhancer,
        assistant_models: LocalAssistantModels,
        config: RuntimeConfig,
    ) -> None:
        super().__init__(state, lock, config)
        self._generation = generation_handler
        self._pipelines = pipelines_handler
        self._text_handler = text_handler
        self._lora_catalog_provider = lora_catalog_provider
        self._prompt_enhancer_pipeline_class = prompt_enhancer_pipeline_class
        self._gemini_pipeline = gemini_pipeline
        self._qwen_enhancer = qwen_enhancer
        self._assistant_models = assistant_models
        # One Gemini enhance at a time, manual or automatic, as the generation gate allowed.
        # It bounds the API cost of a Remote client that sends many requests. A manual
        # request that finds it taken gets a 409. An automatic rewrite waits for it.
        self._gemini_enhance_slot = Lock()

    def _random_seed(self) -> int:
        return random.randint(0, _MAX_ENHANCE_SEED)

    def status(
        self, *, prefer_gemini: bool, model: OfferingId | None = None
    ) -> PromptEnhancerStatusResponse:
        """Flags for the Home Enhance control. ``prefer_gemini`` is Remote's default.

        ``model`` is the form's model: ``localTextEncoding`` is then what a generation on that
        model would use, not the active model (a form can pick another one).
        """
        settings = self.state.app_settings
        has_gemini = bool(settings.gemini_api_key.strip())
        local_downloaded = (
            self._text_handler.resolve_prompt_enhancer_root_if_downloaded() is not None
        )
        has_gemma = local_downloaded and not self.config.force_api_generations
        has_qwen = self._qwen_available()
        has_local = has_gemma or has_qwen
        # "local" in the preference is the local enhancer the setting picks, if it is there.
        local: EnhanceProvider = (
            "qwen" if has_qwen and (settings.local_prompt_enhancer == "qwen" or not has_gemma) else "local"
        )
        if prefer_gemini:
            default_provider: EnhanceProvider = (
                "api" if has_gemini else local if has_local else "api"
            )
        else:
            preferred: EnhanceProvider = (
                "api"
                if settings.prompt_enhancer_provider_preference == "api" or not has_local
                else local
            )
            default_provider = (
                local
                if preferred == "api" and not has_gemini and has_local
                else preferred
            )
        local_encoding = self._text_handler.should_use_local_encoding(
            None if model is None else resolve_offering_local_model_id(self.models_dir, model)
        )
        compile_on = (
            settings.use_torch_compile and self.config.torch_compile_available
        )
        base_reason, reason_by_feature = nag_unavailable_reasons(
            nag_scale=settings.nag_scale, local_encoding=local_encoding, compile_on=compile_on
        )
        return PromptEnhancerStatusResponse(
            exploreAutoEnhancePrompts=settings.explore_auto_enhance_prompts,
            hasGeminiApiKey=has_gemini,
            localEnhancementSupported=has_gemma,
            qwenEnhancementSupported=has_qwen,
            defaultProvider=default_provider,
            canToggleProvider=has_gemma + has_qwen + has_gemini >= 2,
            showManualEnhance=not settings.explore_auto_enhance_prompts,
            nagUnavailableReason=base_reason,
            nagUnavailableReasonByFeature=reason_by_feature,
            showNagStrengthControls=settings.show_nag_strength_controls,
            localTextEncoding=local_encoding,
        )

    def _automatic_enhancement_seed(
        self, generation_seed: int, *, explicit_generation_seed: bool
    ) -> int:
        """The seed an automatic rewrite runs on, given the seed the generation resolved to.

        Automatic enhancement is part of what produces the video: the model never sees the
        prompt as typed, only the rewrite. Drawing that rewrite independently would leave a
        pinned local generation irreproducible — same seed, different prompt, different clip —
        so an explicit request seed or seed lock makes the rewrite ride the generation's seed.
        An unlocked request without an explicit seed draws fresh like manual Enhance does.
        """
        if explicit_generation_seed or self.state.app_settings.seed_locked:
            return generation_seed
        return self._random_seed()

    def enhance(self, req: EnhancePromptRequest) -> EnhancePromptResponse:
        return self._run_on_provider(
            req.provider, lambda local_source: self._resolve_and_enhance(req, local_source)
        )

    def describe_msr_references(
        self,
        req: DescribeMsrReferencesRequest,
        references: MsrReferences,
    ) -> DescribeMsrReferencesResponse:
        """Describe the reference images of a Multiple Subject Reference run, in one model call.

        The same two providers and the same guards as manual Enhance. A Gemini call uploads the
        images, so the caller must have chosen Gemini for this click.
        """
        subject_paths, scene_path, origins = references.subjects, references.scene, references.origins
        paths = [*subject_paths, *([scene_path] if scene_path else [])]
        for path in paths:
            validate_image_file(path)
        scene_index = len(subject_paths) if scene_path is not None else None
        frames = [
            SceneFrame(
                path=path,
                time_seconds=0.0,
                label=f"Image {number}, the scene." if index == scene_index else f"Image {number}.",
            )
            for index, path in enumerate(paths)
            for number in [index + 1]
        ]
        count = len(paths)
        note = (
            f"Write the {count} lines, Image 1 to Image {count}, then the Style line."
            if count > 1
            else "Write the line for Image 1, then the Style line."
        ) + "".join(origin_note(number, origin) for number, origin in enumerate(origins, start=1))

        def work(local_source: LocalSource | None) -> str:
            with self._held_local_enhancer(local_source) as local:
                reply = self._call_video_rewrite(
                    note,
                    frames,
                    build_msr_descriptions_system_prompt(),
                    role="references",
                    provider=req.provider,
                    local_source=local_source,
                    seed=self._random_seed(),
                    pipeline=local,
                )
            # A Stop during the call ends here. Only the local path holds the generation slot.
            if local is not None:
                self._generation.raise_if_cancelled()
            return reply

        reply = self._run_on_provider(req.provider, work).enhancedPrompt
        filled = parse_fill_reply(reply, count, scene_index=scene_index)
        return DescribeMsrReferencesResponse(
            subjects=filled.bodies[: len(subject_paths)],
            scene=None if scene_index is None else filled.bodies[scene_index],
            style=filled.style,
            roles=[origin_role(origin) for origin in origins[: len(subject_paths)]],
        )

    def _ask_msr_script(
        self,
        provider: EnhanceProvider,
        local_source: LocalSource | None,
        system: str,
        user_text: str,
        reply_start: str,
    ) -> str:
        """One script request to Gemini or the local enhancer."""
        if provider == "api":
            settings = self.state.app_settings
            return self._gemini_pipeline.enhance_t2v(
                user_text,
                system,
                self._random_seed(),
                api_key=settings.gemini_api_key.strip(),
                model=resolve_gemini_model(settings.gemini_model),
                max_output_tokens=_MSR_SCRIPT_MAX_TOKENS,
            )
        with self._held_local_enhancer(local_source) as local:
            assert local is not None
            return local.enhance_t2v(
                user_text,
                system,
                self._random_seed(),
                max_output_tokens=_MSR_SCRIPT_MAX_TOKENS,
                block_repeats=False,
                reply_start=reply_start,
            )

    def enhance_msr_script(self, req: EnhanceMsrScriptRequest) -> EnhanceMsrScriptResponse:
        """Enhance the script of a Multiple Subject Reference run, text only.

        A one-line idea is written as full shots in the style of the LoRA authors' prompts; when
        that reply breaks a rule, the idea stays one framed shot with a note. A script with shots
        keeps the user's words and takes only the framings, from '<n>. <framing> | <action>'
        lines. The script is assembled in code from the reply.
        """
        def asker(system: str, user_text: str, reply_start: str) -> Callable[[LocalSource | None], str]:
            def ask(local_source: LocalSource | None) -> str:
                return self._ask_msr_script(req.provider, local_source, system, user_text, reply_start)

            return ask

        shot_count = len([part for part in req.script.split("|") if part.strip()])
        if shot_count <= 1:
            full_user = msr_full_shots_request(req.script, req.descriptions, req.seconds, req.roles)
            ask_full = asker(build_msr_full_shots_system_prompt(), full_user, full_shots_reply_start())
            full_reply = self._run_on_provider(req.provider, ask_full).enhancedPrompt
            full = assemble_full_shots(req.script, parse_full_shots(full_reply), req.seconds, req.descriptions)
            if full is not None:
                return EnhanceMsrScriptResponse(script=keep_wearing(req.script, full), note=None)
            logger.info("Full shots unusable; the idea stays one framed shot")
            one = assemble_framed_script(req.script, [None], req.seconds, req.descriptions)
            return EnhanceMsrScriptResponse(
                script=keep_wearing(req.script, one),
                note="The idea was kept as one shot. Split it with ' | ' to choose the shots yourself.",
            )

        ask = asker(
            build_msr_script_system_prompt(),
            msr_script_request(req.script, req.descriptions, req.seconds, req.roles),
            script_reply_start(),
        )
        reply = self._run_on_provider(req.provider, ask).enhancedPrompt
        framings = framings_by_shot(parse_shot_lines(reply, req.descriptions), shot_count)
        if None in framings:
            logger.info("Shot framing: %d of %d shots got a default framing", framings.count(None), shot_count)
        script = assemble_framed_script(req.script, framings, req.seconds, req.descriptions)
        return EnhanceMsrScriptResponse(script=keep_wearing(req.script, script), note=None)

    @contextmanager
    def _held_local_enhancer(self, local_source: LocalSource | None) -> Iterator[LocalPromptEnhancer | None]:
        """The local enhancer, loaded once for every call in the block. None on Gemini."""
        if local_source is None:
            yield None
            return
        pipeline = self._load_prompt_enhancer_pipeline(local_source)
        with pipeline.loaded():
            yield pipeline

    def _run_on_provider(
        self, provider: EnhanceProvider, work: Callable[[LocalSource | None], str]
    ) -> EnhancePromptResponse:
        if provider == "api":
            return self._enhance_with_gemini(work)
        return self._enhance_locally(work, qwen=provider == "qwen")

    def _enhance_with_gemini(self, work: Callable[[LocalSource | None], str]) -> EnhancePromptResponse:
        """Manual Enhance on Gemini: an HTTP call that needs no GPU, so it runs beside a generation.

        It must not touch the generation slot. ``start_api_generation`` clears the Stop request
        of a running generation, and ``complete_generation`` or ``fail_generation`` would
        overwrite that generation's state.
        """
        if not self.state.app_settings.gemini_api_key.strip():
            raise HTTPError(400, "GEMINI_API_KEY_MISSING")
        if not self._gemini_enhance_slot.acquire(blocking=False):
            raise HTTPError(409, "Enhance already in progress")
        try:
            enhanced = work(None)
        except HTTPError:
            raise
        except Exception as e:
            raise HTTPError(500, str(e)) from e
        finally:
            self._gemini_enhance_slot.release()
        return EnhancePromptResponse(enhancedPrompt=enhanced)

    def _qwen_available(self) -> bool:
        """The assistant's Qwen and its runtime are downloaded, on a machine that runs locally."""
        if self.config.force_api_generations:
            return False
        try:
            return QWEN_ENHANCE_MODEL in self._assistant_models.installed()
        except AssistantModelError:
            return False

    def _with_local_choice(self, gemma_root: str | None) -> LocalSource | None:
        """The local enhancer an automatic rewrite runs on: Qwen only when Settings picks it, else
        Gemma. Qwen downloaded for the assistant alone does not start running every rewrite."""
        if self.state.app_settings.local_prompt_enhancer == "qwen" and self._qwen_available():
            return self._qwen_enhancer
        return gemma_root

    def _enhance_locally(
        self, work: Callable[[LocalSource | None], str], *, qwen: bool
    ) -> EnhancePromptResponse:
        # Enhance never occupies the GPU slot (see PipelinesHandler.
        # evict_resident_pipeline) but still needs to mutually exclude with
        # generation and with itself — an abandoned/orphaned enhance call (e.g. the tab reloaded
        # mid-request) must not race a Generate click, a second Enhance click, or a generation
        # that's still loading its pipeline (reserved_generation_start covers that window; a bare
        # is_generation_running() check does not — see its own docstring). The "api" generation
        # slot gives us the mutual exclusion for free: it's the same bookkeeping every other
        # handler already does, and it doesn't require gpu_slot to be set.
        with self._generation.reserved_generation_start():
            local_source: LocalSource | None
            if qwen:
                if not self._qwen_available():
                    raise HTTPError(409, "Download Qwen in Settings > Models to enhance with it.", code="LOCAL_QWEN_NOT_AVAILABLE")
                local_source = self._qwen_enhancer
            else:
                local_source = self._text_handler.resolve_prompt_enhancer_root_if_downloaded()
            if local_source is None:
                raise HTTPError(409, "LOCAL_TEXT_ENCODER_NOT_AVAILABLE")

            generation_id = uuid.uuid4().hex[:8]
            self._generation.start_api_generation(generation_id)
            try:
                enhanced = work(local_source)
            except HTTPError as e:
                self._generation.fail_generation(e.detail)
                raise
            except AssistantModelError as e:
                # Qwen is busy with an assistant turn, or could not start.
                self._generation.fail_generation(str(e))
                raise HTTPError(409, str(e)) from e
            except Exception as e:
                # fail_generation also clears a cancelled reservation; a Stop is not an error.
                self._generation.fail_generation(str(e))
                if is_cancel_exception(e):
                    logger.info("Enhance cancelled by user")
                    raise HTTPError(409, "Stopped.", code="ENHANCE_CANCELLED") from e
                raise HTTPError(500, str(e)) from e

            self._generation.complete_generation(enhanced)
            return EnhancePromptResponse(enhancedPrompt=enhanced)

    def _resolve_and_enhance(self, req: EnhancePromptRequest, local_source: LocalSource | None) -> str:
        if req.imagePaths:
            return self._resolve_and_enhance_media(
                req,
                local_source,
                frames=self._sheet_frames(req.imagePaths, req.resolution, req.aspectRatio),
            )
        video_path = normalize_optional_path(req.videoPath)
        if video_path is None:
            return self._resolve_and_enhance_media(req, local_source, frames=None)
        window = req.replacedWindow
        source_video = SourceVideo(
            path=video_path,
            replaced_window=None if window is None else (window.start, window.end),
            # The request only has an image beside a video when it names an IC-LoRA.
            reference_image_path=(
                normalize_optional_path(req.imagePath) if req.icLoraId is not None else None
            ),
        )
        ic_lora = (
            None if req.icLoraId is None else self._lora_catalog_provider.get_ic_lora(req.icLoraId)
        )
        with self._video_frames(source_video, ic_lora) as frames:
            return self._resolve_and_enhance_media(req, local_source, frames=frames)

    def _sheet_frames(
        self,
        paths: Sequence[str],
        resolution: LTXVideoGenResolution | None = None,
        aspect_ratio: LTXVideoGenAspectRatio | None = None,
        *,
        sheet_path: str | None = None,
    ) -> list[SceneFrame]:
        """Build or reuse the reference sheet in ``.in-flight`` and return it as one frame."""
        for path in paths:
            # Before it reaches either provider: Gemini would otherwise get unchecked file bytes.
            validate_image_file(path)
        if sheet_path is not None and Path(sheet_path).is_file():
            return [reference_sheet_still(sheet_path)]
        canvas = denoise_canvas_for(
            resolution or "720p", aspect_ratio or "16:9", name=UNNAMED_RECIPE
        )
        try:
            sheet = ensure_reference_sheet(
                paths, *canvas, in_flight_dir=self.config.in_flight_dir
            )
        except (OSError, ValueError) as exc:
            raise HTTPError(400, "Invalid image file") from exc
        return [reference_sheet_still(str(sheet))]

    @contextmanager
    def _video_frames(
        self, source_video: SourceVideo, ic_lora: IcLoraCatalogItem | None
    ) -> Iterator[list[SceneFrame]]:
        """Stills of the source video, after the IC-LoRA's look image if there is one.

        The files are removed when the context exits. The look image is the user's own file
        and stays. A look image needs ``ic_lora`` to say which frame it conditions. An unknown
        IC-LoRA id leaves it out here and is a 404 further on.
        """
        reference: SceneFrame | None = None
        if source_video.reference_image_path is not None and ic_lora is not None:
            if not ic_lora.allows_reference_image:
                raise HTTPError(400, "This IC-LoRA does not take a reference image")
            # Before it reaches either provider: Gemini would otherwise get unchecked file bytes.
            validate_image_file(source_video.reference_image_path)
            reference = reference_frame(ic_lora, source_video.reference_image_path)
        try:
            with sampled_video_frames(
                source_video.path, replaced_window=source_video.replaced_window
            ) as frames:
                yield frames if reference is None else [reference, *frames]
        except MediaError as exc:
            # No path in the message: Remote error bodies must not carry filesystem paths.
            raise HTTPError(400, "Invalid video file") from exc

    def _resolve_and_enhance_media(
        self,
        req: EnhancePromptRequest,
        local_source: LocalSource | None,
        frames: Sequence[SceneFrame] | None,
    ) -> str:
        if req.mediaType == "image":
            # No catalog LoRA concept for images (validated at the request level) — always an
            # explicit, image-domain system prompt, never the video-oriented generic fallback.
            system_prompt = (
                build_image_edit_system_prompt() if req.imagePath is not None
                else build_image_preset_system_prompt(req.preset) if req.preset is not None
                else build_image_generation_system_prompt()
            )
            return self._run_free_rewrite(req, system_prompt, local_source)

        if req.icLoraId is not None:
            ic_lora = self._lora_catalog_provider.get_ic_lora(req.icLoraId)
            if ic_lora is None:
                raise HTTPError(404, "LORA_CATALOG_ID_NOT_FOUND")
            return self._enhance_ic_lora(ic_lora, req, local_source, frames)

        if req.loraCatalogIds:
            loras: list[LoraPromptGuidance] = []
            for catalog_id in req.loraCatalogIds:
                lora = self._lora_catalog_provider.get_lora(catalog_id)
                if lora is None:
                    raise HTTPError(404, "LORA_CATALOG_ID_NOT_FOUND")
                loras.append(lora)
            return self._enhance_loras(loras, req, local_source)

        if req.customLoraIds:
            record = read_custom_lora(self.models_dir, req.customLoraIds[0])
            if record is None:
                raise HTTPError(404, "CUSTOM_LORA_NOT_FOUND")
            return self._enhance_loras([custom_lora_prompt_guidance(record)], req, local_source)

        if req.conditioningType is not None:
            system_prompt = build_conditioning_system_prompt(req.conditioningType)
            return self._run_free_rewrite(req, system_prompt, local_source)

        return self._run_free_rewrite(
            req, self._default_video_system_prompt(req, has_video=frames is not None), local_source, frames
        )

    def _default_video_system_prompt(
        self, req: EnhancePromptRequest, *, has_video: bool
    ) -> str | None:
        if req.keyframes:
            return self._keyframe_system_prompt()
        # A source video is a vision input like an image, so it takes the image-to-video style.
        return self._video_system_prompt(t2v=req.imagePath is None and not has_video)

    def _keyframe_system_prompt(self, model_id: LTXLocalModelId | None = None) -> str:
        spec = self._text_handler.ltx_model_spec(model_id)
        audio_visual = spec is not None and spec.wants_audio_visual_captions
        return build_keyframe_enhancement_system_prompt(audio_visual=audio_visual)

    def _video_system_prompt(
        self, *, t2v: bool, model_id: LTXLocalModelId | None = None
    ) -> str | None:
        """The model's own caption style, or None to keep each provider's default.

        Only the audio-visual generations (2.5) need this: their captions cover the soundscape,
        which neither the generic Gemini fallback nor a 2.3-era prompt asks for.
        """
        spec = self._text_handler.ltx_model_spec(model_id)
        if spec is None or not spec.wants_audio_visual_captions:
            return None
        return build_audio_visual_caption_system_prompt(t2v=t2v)

    def resolve_for_generation(
        self,
        prompt: str,
        *,
        provenance: PromptProvenance,
        generation_seed: int,
        explicit_generation_seed: bool = False,
        image_path: str | None = None,
        last_image_path: str | None = None,
        keyframes: list[KeyframeStill] | None = None,
        duration: int | None = None,
        fps: int | None = None,
        ic_lora: IcLoraCatalogItem | None = None,
        loras: Sequence[LoraEntry] | None = None,
        conditioning_type: ConditioningType | None = None,
        local_model_id: LTXLocalModelId | None = None,
        explore_generation: bool = False,
        audio_path: str | None = None,
        source_video: SourceVideo | None = None,
        panel_paths: Sequence[str] = (),
        negative_prompt: str = "",
    ) -> ResolvedGenerationPrompt:
        """The single enhancement policy for prompt-bearing local generation.

        Local encoding attempts a rewrite unless this is an Explore generation with
        auto-enhance off. API encoding forwards ``enhance_prompt`` according to the T2V/I2V
        settings (I2V and keyframe jobs use the I2V toggle; T2V, IC-LoRA, and A2V —
        including A2V with an optional start frame — use T2V). Three things still suppress
        both paths: an "enhanced" provenance, meaning the
        user already ran Enhance by hand and kept the result (rewriting a rewrite drifts the
        prompt away from what they approved); an empty prompt, which has nothing to expand (unless a source video lets
        the rewrite write one, see ``SourceVideo.writes_blank_prompt``); and Explore auto-enhance
        off, which sends the prompt as typed (Gen Space is unchanged).

        The two text-encoding paths enhance in different places: API encoding rewrites
        server-side inside the same /prompt-embedding call, so it only needs the flag forwarded.
        Local encoding has no such step, so the rewrite happens here — without it the model sees
        the prompt as typed, which for a version captioned in 150-220 word audio-visual
        paragraphs (2.5) lands far outside its training distribution and it invents the rest.

        ``loras`` are the plain LoRA entries the request selected. Catalog entries get the
        same catalog-aware treatment manual Enhance gives them, and saved custom LoRAs get what
        the user told the enhancer when adding the LoRA (description, trigger, and examples).

        ``generation_seed`` is the seed the caller already resolved for this run (an explicit
        request seed, the lock, or a fresh draw). It reaches the rewrite when
        ``explicit_generation_seed`` is true or seed locking is enabled — see
        _automatic_enhancement_seed() — and never reaches the API path, whose ``enhance_prompt``
        flag takes no seed.

        ``source_video`` is the source video of an IC-LoRA, Extend, or Retake job. The rewrite
        then sees a few stills of it, on local Gemma or, only when the user explicitly chose
        Gemini as the enhancer provider and stored a key, on Gemini. See ``SourceVideo`` for what
        it carries and ``enhance_for_generation`` for the rewrite.

        ``panel_paths`` are the ordered reference images of an image-list IC-LoRA (Ingredients).
        The rewrite sees them like a source video, with the same Gemini consent rule. A blank
        prompt is still not rewritten: the IC-LoRA create and run refuse it first.

        Must be called before the pipeline is loaded and before start_generation: the enhancer
        needs the VRAM a resident pipeline holds, and PipelinesHandler refuses to evict one
        while a generation is running.
        """
        preview = self._preview_resolution(
            prompt,
            provenance=provenance,
            explore_generation=explore_generation,
            local_model_id=local_model_id,
            ic_lora=ic_lora,
            source_video=source_video,
            panel_paths=panel_paths,
        )
        if preview is not None:
            if preview.skip_recipe_wrap and provenance != "enhanced" and prompt.strip():
                logger.info(
                    "Explore auto-enhance off: sending prompt as typed (%d chars)",
                    len(prompt),
                )
            return preview
        enhanced, rewritten = self.enhance_for_generation(
            prompt,
            generation_seed=generation_seed,
            explicit_generation_seed=explicit_generation_seed,
            image_path=image_path,
            last_image_path=last_image_path,
            keyframes=keyframes,
            duration=duration,
            fps=fps,
            ic_lora=ic_lora,
            loras=self._resolve_generation_loras(loras),
            conditioning_type=conditioning_type,
            local_model_id=local_model_id,
            source_video=source_video,
            panel_paths=panel_paths,
            negative_prompt=negative_prompt,
        )
        return ResolvedGenerationPrompt(enhanced, False, rewritten, False)

    def preview_prompt_provenance(
        self,
        prompt: str,
        *,
        provenance: PromptProvenance,
        explore_generation: bool = False,
        local_model_id: LTXLocalModelId | None = None,
        force_api: bool = False,
    ) -> PromptProvenanceLabel:
        """Only the ``prompt_provenance`` label of ``preview_prompt_analytics``."""
        fields = self.preview_prompt_analytics(
            prompt,
            provenance=provenance,
            explore_generation=explore_generation,
            local_model_id=local_model_id,
            force_api=force_api,
        )
        return cast(PromptProvenanceLabel, fields["prompt_provenance"])

    def preview_prompt_analytics(
        self,
        prompt: str,
        *,
        provenance: PromptProvenance,
        explore_generation: bool = False,
        local_model_id: LTXLocalModelId | None = None,
        force_api: bool = False,
    ) -> dict[str, JSONValue]:
        """The analytics prompt fields for this request, without rewriting the prompt:
        ``prompt_provenance``, and for an auto-enhanced run who rewrites it.

        A local rewrite that has not run yet counts as auto-enhanced. That is the
        mode this run requested; a later Gemma fallback still used that mode.
        """
        preview = self._preview_resolution(
            prompt,
            provenance=provenance,
            explore_generation=explore_generation,
            local_model_id=local_model_id,
            force_api=force_api,
        )
        if preview is None:
            preview = ResolvedGenerationPrompt(prompt, False, True)
        label = shared_prompt_provenance_label(
            provenance,
            enhanced_locally=preview.enhanced_locally,
            enhance_via_api=preview.enhance_via_api,
        )
        enhancer = (
            "ltx-api"
            if preview.enhance_via_api
            else local_enhancer_name(self.local_video_enhancer(local_model_id))
        )
        return {"prompt_provenance": label, **prompt_enhancer_details(label, enhancer)}

    def _preview_resolution(
        self,
        prompt: str,
        *,
        provenance: PromptProvenance,
        explore_generation: bool,
        local_model_id: LTXLocalModelId | None,
        force_api: bool = False,
        ic_lora: IcLoraCatalogItem | None = None,
        source_video: SourceVideo | None = None,
        panel_paths: Sequence[str] = (),
    ) -> ResolvedGenerationPrompt | None:
        """Resolution when no in-app rewrite is required.

        None means a rewrite will be attempted here: on the local enhancer, or on Gemini for a source
        video when the user chose Gemini.
        """
        if explore_generation and ic_lora is not None and ic_lora_skips_prompt_enhancement(ic_lora.id):
            return ResolvedGenerationPrompt(prompt, False, False, False)
        decided = shared_resolution_for_provenance(
            provenance,
            prompt=prompt,
            explore_generation=explore_generation,
            explore_auto_enhance_prompts=self.state.app_settings.explore_auto_enhance_prompts,
            use_local_encoding=self._text_handler.should_use_local_encoding(local_model_id),
            prompt_enhancer_enabled=self.state.app_settings.prompt_enhancer_enabled,
            local_enhancer_available=self.local_video_enhancer(local_model_id) is not None,
            force_api=force_api,
            gemini_video_enhance=self._wants_gemini_media_enhance(source_video, panel_paths),
            enhance_blank_prompt=writes_blank_prompt(source_video),
        )
        if decided is None:
            return None
        enhance_via_api, enhanced_locally, skip_recipe_wrap = decided
        return ResolvedGenerationPrompt(prompt, enhance_via_api, enhanced_locally, skip_recipe_wrap)

    def gemini_video_enhance_enabled(self) -> bool:
        """Whether an automatic rewrite may go to Gemini.

        Manual Enhance with Gemini is an explicit click. Automatic enhancement is not, and a
        video or panel rewrite would upload stills of the user's media. So every automatic
        Gemini rewrite needs an explicit provider choice (not the default that merely follows a
        stored key) as well as the key.
        """
        settings = self.state.app_settings
        return (
            settings.prompt_enhancer_provider_preference == "api"
            and bool(settings.gemini_api_key.strip())
        )

    def _wants_gemini_media_enhance(
        self, source_video: SourceVideo | None, panel_paths: Sequence[str]
    ) -> bool:
        return (source_video is not None or bool(panel_paths)) and self.gemini_video_enhance_enabled()

    def api_enhance_prompt(
        self,
        prompt: str,
        *,
        provenance: PromptProvenance,
        image_path: str | None = None,
        keyframes: list[KeyframeStill] | None = None,
        audio_path: str | None = None,
    ) -> bool:
        """Whether the LTX API should rewrite this prompt on the server.

        Used for API text encoding (``enhance_prompt`` on /prompt-embedding) and for
        fully-remote video (``enhance_prompt`` on /v2/text-to-video and siblings). The
        LTX gateway defaults that flag to true when omitted, so callers must send it.

        One setting covers every conditioning: the conditioning arguments stay in the
        signature because callers pass them, but they no longer select between gates.
        """
        if provenance == "enhanced" or not prompt.strip():
            return False
        return self.state.app_settings.prompt_enhancer_enabled

    def _resolve_generation_loras(
        self, loras: Sequence[LoraEntry] | None
    ) -> list[LoraPromptGuidance]:
        """The prompt-enhancer guidance behind a generation's selected plain LoRAs.

        Unlike manual Enhance, an unresolvable id doesn't 404: automatic enhancement is a
        quality step layered onto a generation the user already started, so a stale id costs
        the catalog treatment rather than the run.
        """
        items: list[LoraPromptGuidance] = []
        for entry in loras or ():
            if entry.catalogId is not None:
                lora = self._lora_catalog_provider.get_lora(entry.catalogId)
                if lora is None:
                    logger.info("Skipping unknown LoRA catalog id for enhancement: %s", entry.catalogId)
                    continue
                if lora.prompt_template is not None:
                    continue
                items.append(lora)
            elif entry.customLoraId is not None:
                record = read_custom_lora(self.models_dir, entry.customLoraId)
                if record is None:
                    logger.info("Skipping unknown custom LoRA for enhancement: %s", entry.customLoraId)
                    continue
                items.append(custom_lora_prompt_guidance(record))
        return items

    def enhance_for_generation(
        self,
        prompt: str,
        *,
        generation_seed: int,
        explicit_generation_seed: bool,
        image_path: str | None,
        last_image_path: str | None = None,
        keyframes: list[KeyframeStill] | None = None,
        duration: int | None = None,
        fps: int | None = None,
        ic_lora: IcLoraCatalogItem | None = None,
        loras: Sequence[LoraPromptGuidance] | None = None,
        conditioning_type: ConditioningType | None = None,
        local_model_id: LTXLocalModelId | None = None,
        source_video: SourceVideo | None = None,
        panel_paths: Sequence[str] = (),
        negative_prompt: str = "",
    ) -> tuple[str, bool]:
        """Rewrite ``prompt`` on the local enhancer: ``(prompt, rewritten)``.

        With a ``source_video`` or ``panel_paths`` the rewrite sees stills of it or the panel
        images, and runs on Gemini instead of the local enhancer when the user explicitly chose
        Gemini (see ``gemini_video_enhance_enabled``). Local stays the default. Without media, the
        rewrite is always local. Local is Gemma, or Qwen when Settings picks it and it is downloaded. An IC-LoRA job that has nothing to show (Gen Space, the
        Studio form) keeps its text-only rewrite. A Gemini rewrite waits for the one Gemini slot.

        ``rewritten`` is False on every fallback below, which is what lets a caller's run log
        distinguish "the enhancer rewrote this" from "the enhancer never ran".

        Home auto-enhance calls this whenever the enhancer checkpoint is on disk, including
        when text embeddings come from the API. A plain API-encoding run with no local
        checkpoint still enhances server-side and never gets here. Deliberately not
        `enhance()` — the caller already holds the generation slot, and the provider is not a
        request choice: it is local unless the settings send a source video to Gemini.

        Only cancellation is re-raised. Enhancement is otherwise a quality step, so a missing
        checkpoint or failed rewrite degrades to a deterministic fallback rather than failing
        the generation.
        """
        loras = loras or []
        if not prompt.strip() and not writes_blank_prompt(source_video):
            return prompt, False
        local_source = self.local_video_enhancer(local_model_id)
        use_gemini = self._wants_gemini_media_enhance(source_video, panel_paths)
        if local_source is None and not use_gemini:
            logger.info("Skipping automatic enhancement: no local prompt enhancer downloaded")
            return self._generation_fallback_prompt(prompt, ic_lora, loras), False

        try:
            seed = self._automatic_enhancement_seed(
                generation_seed, explicit_generation_seed=explicit_generation_seed
            )
            if panel_paths:
                assert ic_lora is not None, "panel images come with an IC-LoRA"
                with self._gemini_enhance_slot if use_gemini else nullcontext():
                    enhanced = self._enhance_panels_for_generation(
                        prompt,
                        panel_paths,
                        ic_lora=ic_lora,
                        seed=seed,
                        provider="api" if use_gemini else "local",
                        local_source=local_source,
                        sheet_path=image_path,
                        negative_prompt=negative_prompt,
                    )
            elif source_video is not None:
                with self._gemini_enhance_slot if use_gemini else nullcontext():
                    enhanced = self._enhance_video_for_generation(
                        prompt,
                        source_video,
                        ic_lora=ic_lora,
                        seed=seed,
                        provider="api" if use_gemini else "local",
                        local_source=local_source,
                        local_model_id=local_model_id,
                        negative_prompt=negative_prompt,
                    )
            else:
                assert local_source is not None
                pipeline = self._load_prompt_enhancer_pipeline(local_source)
                if ic_lora is not None:
                    enhanced = ic_lora_rewrite(
                        ic_lora,
                        lambda system_prompt: pipeline.enhance_t2v(
                            prompt,
                            system_prompt=system_prompt,
                            seed=seed,
                            negative_prompt=negative_prompt,
                        ),
                    )
                else:
                    system_prompt = self._generation_system_prompt(
                        loras=loras,
                        image_path=image_path,
                        keyframes=keyframes,
                        conditioning_type=conditioning_type,
                        local_model_id=local_model_id,
                    )
                    if image_path is not None or keyframes:
                        first_path = image_path or (keyframes[0][0] if keyframes else None)
                        assert first_path is not None
                        enhanced = pipeline.enhance_i2v(
                            prompt,
                            first_path,
                            system_prompt=system_prompt,
                            seed=seed,
                            last_image_path=None if keyframes else last_image_path,
                            keyframes=keyframes,
                            duration=duration,
                            fps=fps,
                            negative_prompt=negative_prompt,
                        )
                    else:
                        enhanced = pipeline.enhance_t2v(
                            prompt,
                            system_prompt=system_prompt,
                            seed=seed,
                            negative_prompt=negative_prompt,
                        )
                    if enhanced.strip():
                        # Deterministic, same as manual Enhance: the rewrite is asked for the
                        # trigger phrases, never trusted to have kept them.
                        enhanced = enforce_trigger_placements(enhanced, loras)
        except Exception as exc:
            if is_cancel_exception(exc):
                raise
            logger.warning("Automatic local enhancement failed; using the fallback prompt", exc_info=True)
            return self._generation_fallback_prompt(prompt, ic_lora, loras), False

        if not enhanced.strip():
            return self._generation_fallback_prompt(prompt, ic_lora, loras), False
        logger.info(
            "Enhanced prompt locally for generation (%d -> %d chars)",
            len(prompt),
            len(enhanced),
        )
        return enhanced, True

    def local_video_enhancer(self, local_model_id: LTXLocalModelId | None = None) -> LocalSource | None:
        """The local enhancer an automatic video rewrite runs on, or None when none is downloaded."""
        return self._with_local_choice(
            self._text_handler.resolve_prompt_enhancer_root_if_downloaded(model_id=local_model_id)
        )

    def local_image_enhancer(self) -> LocalSource | None:
        """The local enhancer an image rewrite may use, or None.

        None on an API-only machine (`force_api_generations`): local enhancement is not
        supported there, as `status()` reports. The image job then rewrites on Gemini if the
        user chose it, else keeps the typed prompt.
        """
        if self.config.force_api_generations:
            return None
        return self._with_local_choice(self._text_handler.resolve_prompt_enhancer_root_if_downloaded())

    def _image_rewrite_wanted(
        self, prompt: str, provenance: PromptProvenance, preset: ImagePreset | None
    ) -> bool:
        """The prompt is still as typed, and Explore auto-enhance is on or a preset asks for it.

        A preset is an explicit request for its kind of image, so it rewrites with auto-enhance off.
        """
        settings = self.state.app_settings
        return not (
            provenance == "enhanced"
            or not prompt.strip()
            or not (settings.explore_auto_enhance_prompts or preset is not None)
        )

    def rewrite_image_prompt(
        self,
        prompt: str,
        *,
        provenance: PromptProvenance,
        generation_seed: int,
        explicit_generation_seed: bool,
        preset: ImagePreset | None = None,
        lease_gpu: Callable[[], AbstractContextManager[bool]] = _always_leased,
        raise_if_cancelled: Callable[[], None] = _never_cancelled,
    ) -> ImagePromptRewrite:
        """The automatic rewrite of a text-to-image prompt, for a local job and a fal job.

        Rewrites only when Explore auto-enhance is on and the prompt is still as typed. The
        rewrite runs on the local enhancer (Gemma, or Qwen when chosen) when it is downloaded and ``lease_gpu`` grants the GPU, else
        on Gemini when the user chose Gemini and stored a key. Any failure keeps the typed
        prompt: the image job must not fail for a quality step. Only cancellation is re-raised.
        ``raise_if_cancelled`` runs before each step that takes long.
        """
        if not self._image_rewrite_wanted(prompt, provenance, preset):
            return ImagePromptRewrite(prompt, source=None, wanted=False)
        typed = ImagePromptRewrite(prompt, source=None, wanted=True)
        local_source = self.local_image_enhancer()
        use_gemini = local_source is None and self.gemini_video_enhance_enabled()
        if local_source is None and not use_gemini:
            logger.info("No prompt enhancer available for the image prompt")
            return typed
        seed = self._automatic_enhancement_seed(
            generation_seed, explicit_generation_seed=explicit_generation_seed
        )
        system_prompt = (
            build_image_preset_system_prompt(preset)
            if preset is not None
            else build_image_generation_system_prompt()
        )
        try:
            if local_source is not None:
                with lease_gpu() as leased:
                    if not leased:
                        logger.info("GPU busy: the image prompt is not rewritten locally")
                        return typed
                    # A cancel that came while the lease was taken must not load Gemma.
                    raise_if_cancelled()
                    pipeline = self._load_prompt_enhancer_pipeline(local_source)
                    rewritten = pipeline.enhance_t2v(prompt, system_prompt=system_prompt, seed=seed)
                source: Literal["local", "gemini"] = "local"
            else:
                raise_if_cancelled()
                settings = self.state.app_settings
                with self._gemini_enhance_slot:
                    rewritten = self._gemini_pipeline.enhance_t2v(
                        prompt,
                        system_prompt=system_prompt,
                        seed=seed,
                        api_key=settings.gemini_api_key.strip(),
                        model=resolve_gemini_model(settings.gemini_model),
                    )
                source = "gemini"
        except Exception as exc:
            if is_cancel_exception(exc):
                raise
            logger.warning("Automatic image enhancement failed; using the typed prompt", exc_info=True)
            return typed
        if not rewritten.strip():
            return typed
        return ImagePromptRewrite(rewritten, source=source, wanted=True)

    def _generation_fallback_prompt(
        self,
        prompt: str,
        ic_lora: IcLoraCatalogItem | None,
        loras: Sequence[LoraPromptGuidance],
    ) -> str:
        """Preserve every non-template catalog adapter's trigger when no rewrite is available."""
        items: list[LoraPromptGuidance] = list(loras)
        if ic_lora is not None and ic_lora.prompt_template is None:
            items.append(ic_lora)
        return prompt if not items else enforce_trigger_placements(prompt, items)

    def _generation_system_prompt(
        self,
        *,
        loras: Sequence[LoraPromptGuidance],
        image_path: str | None,
        keyframes: list[KeyframeStill] | None,
        conditioning_type: ConditioningType | None,
        local_model_id: LTXLocalModelId | None = None,
    ) -> str | None:
        if loras:
            # Same treatment manual Enhance's multi-select path applies. It replaces the
            # model's own caption style rather than layering onto it: what the adapters need
            # from the prompt is the more specific constraint, and the LoRA block already
            # carries its own output-format instruction.
            return build_lora_enhancement_system_prompt(loras)
        if conditioning_type is not None:
            # Built-in canny/depth IC-LoRA: no catalog entry to draw from, but the same
            # "describe the reference scene faithfully" discipline manual Enhance applies.
            return build_conditioning_system_prompt(conditioning_type)
        if keyframes:
            return self._keyframe_system_prompt(model_id=local_model_id)
        return self._video_system_prompt(t2v=image_path is None, model_id=local_model_id)

    def _enhance_video_for_generation(
        self,
        prompt: str,
        source_video: SourceVideo,
        *,
        ic_lora: IcLoraCatalogItem | None,
        seed: int,
        provider: EnhanceProvider,
        local_source: LocalSource | None,
        local_model_id: LTXLocalModelId | None,
        negative_prompt: str = "",
    ) -> str:
        """The rewrite of an IC-LoRA, Extend, or Retake job that sees its source video.

        An IC-LoRA gets the same catalog policy manual Enhance gives it, with the stills as
        ground truth. Anything else (Extend, Retake) gets scene context only, so the typed
        prompt keeps the most weight. A template that can't be filled, or an unreadable video,
        raises out to the caller's typed-prompt fallback rather than failing the generation.
        """
        with self._video_frames(source_video, ic_lora) as frames:
            if ic_lora is None:
                return self._run_video_rewrite(
                    prompt,
                    frames,
                    self._video_system_prompt(t2v=False, model_id=local_model_id),
                    role="scene",
                    provider=provider,
                    local_source=local_source,
                    seed=seed,
                    negative_prompt=negative_prompt,
                )
            return ic_lora_rewrite(
                ic_lora,
                lambda system_prompt: self._run_video_rewrite(
                    prompt,
                    frames,
                    system_prompt,
                    role="driving",
                    provider=provider,
                    local_source=local_source,
                    seed=seed,
                    negative_prompt=negative_prompt,
                ),
            )

    def _enhance_panels_for_generation(
        self,
        prompt: str,
        panel_paths: Sequence[str],
        *,
        ic_lora: IcLoraCatalogItem,
        seed: int,
        provider: EnhanceProvider,
        local_source: LocalSource | None,
        sheet_path: str | None = None,
        negative_prompt: str = "",
    ) -> str:
        """The rewrite of an image-list IC-LoRA job. It sees the constructed reference sheet.

        It uses the same catalog policy and reference sheet as manual Enhance. An unreadable image
        or a template that can't be filled raises out to the caller's typed-prompt fallback.
        """
        frames = self._sheet_frames(panel_paths, sheet_path=sheet_path)
        return ic_lora_rewrite(
            ic_lora,
            lambda system_prompt: self._run_video_rewrite(
                prompt,
                frames,
                system_prompt,
                role="panels",
                provider=provider,
                local_source=local_source,
                seed=seed,
                negative_prompt=negative_prompt,
            ),
        )

    def _enhance_loras(
        self, loras: Sequence[LoraPromptGuidance], req: EnhancePromptRequest, local_source: LocalSource | None
    ) -> str:
        # None of the plain LoRAs in the catalog have a prompt_template today (only IC-LoRAs
        # do) — the multi-select path is always a free rewrite.
        system_prompt = build_lora_enhancement_system_prompt(loras)
        enhanced = self._run_free_rewrite(req, system_prompt, local_source)
        return enforce_trigger_placements(enhanced, loras)

    def _enhance_ic_lora(
        self,
        ic_lora: IcLoraCatalogItem,
        req: EnhancePromptRequest,
        local_source: LocalSource | None,
        frames: Sequence[SceneFrame] | None,
    ) -> str:
        if req.imagePaths and not ic_lora.is_sheet_recipe():
            raise HTTPError(422, "This IC-LoRA does not take a list of images")
        # A template scaffold has no image slot. Without a source video or a list of panel
        # images it is a text-only call.
        text_only = ic_lora.prompt_template is not None and frames is None
        target = (
            req.model_copy(update={"imagePath": None, "lastImagePath": None, "keyframes": []})
            if text_only
            else req
        )
        try:
            return ic_lora_rewrite(
                ic_lora,
                lambda system_prompt: self._run_free_rewrite(
                    target, system_prompt, local_source, frames
                ),
            )
        except ValueError as e:
            raise HTTPError(500, f"PROMPT_TEMPLATE_FILL_FAILED: {e}") from e

    def _run_free_rewrite(
        self,
        req: EnhancePromptRequest,
        system_prompt: str | None,
        local_source: LocalSource | None,
        frames: Sequence[SceneFrame] | None = None,
    ) -> str:
        negative_prompt = (req.negativePrompt or "") if self.state.app_settings.nag_scale > 0 else ""
        if frames is not None:
            return self._run_video_rewrite(
                req.prompt,
                frames,
                system_prompt,
                role=video_role(req),
                provider=req.provider,
                local_source=local_source,
                seed=self._random_seed(),
                negative_prompt=negative_prompt,
            )
        # Reject an invalid/unreadable/oversized path before it reaches either provider — the
        # API path in particular would otherwise base64-encode and ship arbitrary file bytes to
        # a third-party API with no gate at all.
        keyframes = self._validated_keyframes(req)
        image_path = (
            None if keyframes else normalize_optional_path(req.imagePath)
        )
        last_image_path = (
            None
            if req.mediaType == "image" or keyframes
            else normalize_optional_path(req.lastImagePath)
        )
        if image_path is not None:
            validate_image_file(image_path)
        if last_image_path is not None:
            validate_image_file(last_image_path)

        seed = self._random_seed()
        first_path = image_path or (keyframes[0][0] if keyframes else None)
        if req.provider == "api":
            resolved_model = resolve_gemini_model(self.state.app_settings.gemini_model)
            logger.info("Enhancing prompt via Gemini API (%s)", resolved_model)
            api_key = self.state.app_settings.gemini_api_key.strip()
            if first_path is not None:
                return self._gemini_pipeline.enhance_i2v(
                    req.prompt,
                    first_path,
                    system_prompt=system_prompt,
                    seed=seed,
                    api_key=api_key,
                    model=resolved_model,
                    last_image_path=last_image_path,
                    keyframes=keyframes,
                    duration=req.duration,
                    fps=req.fps,
                    negative_prompt=negative_prompt,
                )
            return self._gemini_pipeline.enhance_t2v(
                req.prompt,
                system_prompt=system_prompt,
                seed=seed,
                api_key=api_key,
                model=resolved_model,
                negative_prompt=negative_prompt,
            )

        logger.info("Enhancing prompt via the local enhancer")
        assert local_source is not None
        pipeline = self._load_prompt_enhancer_pipeline(local_source)
        if first_path is not None:
            return pipeline.enhance_i2v(
                req.prompt,
                first_path,
                system_prompt=system_prompt,
                seed=seed,
                last_image_path=last_image_path,
                keyframes=keyframes,
                duration=req.duration,
                fps=req.fps,
                negative_prompt=negative_prompt,
            )
        return pipeline.enhance_t2v(
            req.prompt,
            system_prompt=system_prompt,
            seed=seed,
            negative_prompt=negative_prompt,
        )

    def _validated_keyframes(self, req: EnhancePromptRequest) -> list[KeyframeStill] | None:
        if req.mediaType == "image" or not req.keyframes:
            return None
        frames: list[KeyframeStill] = []
        for keyframe in req.keyframes:
            path = normalize_optional_path(keyframe.imagePath)
            if path is None:
                raise HTTPError(400, "Each keyframe requires an image path")
            validate_image_file(path)
            frames.append((path, keyframe.frameIndex, keyframe.strength))
        frames.sort(key=lambda item: item[1])
        return frames

    def _run_video_rewrite(
        self,
        prompt: str,
        frames: Sequence[SceneFrame],
        system_prompt: str | None,
        *,
        role: VideoRole,
        provider: EnhanceProvider,
        local_source: LocalSource | None,
        seed: int,
        negative_prompt: str = "",
    ) -> str:
        """One rewrite call that sees the source video's stills, on either provider."""
        reply = self._call_video_rewrite(
            prompt,
            frames,
            system_prompt,
            role=role,
            provider=provider,
            local_source=local_source,
            seed=seed,
            negative_prompt=negative_prompt,
        )
        # The panel labels are input only. A small model sometimes copies them into the reply.
        return strip_panel_labels(reply) if role == "panels" else reply

    def _call_video_rewrite(
        self,
        prompt: str,
        frames: Sequence[SceneFrame],
        system_prompt: str | None,
        *,
        role: VideoRole,
        provider: EnhanceProvider,
        local_source: LocalSource | None,
        seed: int,
        negative_prompt: str = "",
        pipeline: LocalPromptEnhancer | None = None,
    ) -> str:
        """``pipeline`` is a local enhancer the caller already loaded; else this call loads one."""
        look_images = sum(1 for frame in frames if frame.is_reference)
        logger.info(
            "Video rewrite: %d stills, %d look image(s), role=%s, provider=%s",
            len(frames) - look_images,
            look_images,
            role,
            provider,
        )
        if provider == "api":
            resolved_model = resolve_gemini_model(self.state.app_settings.gemini_model)
            logger.info("Enhancing prompt with video frames via Gemini API (%s)", resolved_model)
            return self._gemini_pipeline.enhance_with_video_frames(
                prompt,
                frames,
                system_prompt,
                seed,
                role,
                api_key=self.state.app_settings.gemini_api_key.strip(),
                model=resolved_model,
                negative_prompt=negative_prompt,
            )
        logger.info("Enhancing prompt with video frames via the local enhancer")
        if pipeline is None:
            assert local_source is not None
            pipeline = self._load_prompt_enhancer_pipeline(local_source)
        return pipeline.enhance_with_video_frames(
            prompt, frames, system_prompt, seed, role, negative_prompt=negative_prompt
        )

    def _load_prompt_enhancer_pipeline(self, local_source: LocalSource) -> LocalPromptEnhancer:
        self._pipelines.evict_resident_pipeline()
        if not isinstance(local_source, str):
            return local_source
        device = get_device_type(self.config.device)
        return self._prompt_enhancer_pipeline_class.create(local_source, device)
