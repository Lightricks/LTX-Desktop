"""Queued Home Multiple Subject Reference (MSR) recipe.

The user supplies up to four subject images, an optional scene and up to two voice clips.
They go into the model as reference tokens, so there is no control clip. The handler owns
the budget, the load and the run. This executor resolves the assets and maps the errors.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pydantic import ValidationError

from _routes._errors import HTTPError
from api_types import (
    IcLoraAudioMode,
    IcLoraGenerateResponse,
    IcLoraGenerateCancelledResponse,
    IcLoraMsrInputs,
    IcLoraMsrStoredParams,
    LTXLocalModelId,
)
from inference.errors import CapabilityFailedError
from inference.interrupt import GenerationCancelledError, is_cancel_exception
from runtime_config.budget_admission import RiskAllowance
from services.features.ic_lora_recipes import IcLoraRecipe
from services.features.video.job_common import (
    UNNAMED_RECIPE,
    AssetLookup,
    capability_failed_from_http,
    denoise_canvas,
    model_from_spec,
    require_existing_asset,
    resolve_generation_seed,
    resolve_job_local_model_id,
    spec_risk_allowance,
)
from services.features.video.text_to_video import (
    VIDEO_OUTPUT_PLAN,
    require_supported_contract_version,
    require_video_output,
)
from services.generation_queue.sessions import JobSession
from services.prompt_enhancement.msr_descriptions import compose_msr_descriptions
from services.generation_queue.types import ExecutionOutcome, OutputAllocation, OutputPlan
from services.records import GenerationRecord


@dataclass(frozen=True, slots=True)
class MsrGenerateRequest:
    catalog_id: str
    variant_id: str | None
    lora_strength: float
    descriptions: str
    script: str
    subject_paths: tuple[str, ...]
    scene_path: str | None
    # Subject slot (1 to 4) to its voice clip. At most two slots have one.
    audio_paths: dict[int, str] = field(default_factory=lambda: {})
    # The size the model denoises. The output is this size snapped to the two-stage grid.
    canvas: tuple[int, int] = (0, 0)
    duration: int = 5
    fps: float = 24.0
    audio_mode: IcLoraAudioMode = "generated"


class ReservedMsrGenerator(Protocol):
    def generate_msr_reserved(
        self,
        req: MsrGenerateRequest,
        *,
        generation_id: str,
        output_path: Path,
        local_model_id: LTXLocalModelId,
        seed: int,
        allowance: RiskAllowance | None = None,
    ) -> IcLoraGenerateResponse: ...


def msr_run_descriptions(params: IcLoraMsrStoredParams) -> str:
    """The Descriptions the model reads. A run with roles is composed now; an older run's text
    was composed by the form and is read as saved."""
    if params.roles is None:
        return params.descriptions
    return compose_msr_descriptions(params.descriptions, params.roles, params.style, params.prompt)


def msr_generate_request(
    recipe: IcLoraRecipe,
    params: IcLoraMsrStoredParams,
    canvas: tuple[int, int],
    *,
    subject_paths: tuple[str, ...] = (),
    scene_path: str | None = None,
    audio_paths: dict[int, str] | None = None,
) -> MsrGenerateRequest:
    """The generate request of an MSR run. Create-time preflight and the executor both build it."""
    return MsrGenerateRequest(
        catalog_id=recipe.catalog_id,
        variant_id=params.loras[0].variantId,
        lora_strength=params.loras[0].scale,
        descriptions=msr_run_descriptions(params),
        script=params.prompt,
        subject_paths=subject_paths,
        scene_path=scene_path,
        audio_paths=audio_paths or {},
        canvas=canvas,
        duration=params.duration,
        fps=params.fps,
        audio_mode=params.audioMode,
    )


class IcLoraMsrRecipeExecutor:
    def __init__(
        self,
        generator: ReservedMsrGenerator,
        assets: AssetLookup,
        models_dir: Callable[[], Path],
        *,
        recipe: IcLoraRecipe,
    ) -> None:
        self._generator = generator
        self._assets = assets
        self._models_dir = models_dir
        self._recipe = recipe

    def validate_params(self, spec: Mapping[str, object], *, contract_version: int) -> None:
        require_supported_contract_version(contract_version)
        try:
            model_from_spec(spec, "params", IcLoraMsrStoredParams)
            model_from_spec(spec, "inputs", IcLoraMsrInputs)
        except (ValidationError, ValueError) as exc:
            raise CapabilityFailedError(str(exc), code="INVALID_GENERATION_SPEC") from exc

    def plan_outputs(self, generation: GenerationRecord) -> tuple[OutputPlan, ...]:
        self.validate_params(generation.spec, contract_version=generation.contract_version)
        return (VIDEO_OUTPUT_PLAN,)

    def _image_path(self, asset_id: str, slot: str) -> str:
        return require_existing_asset(
            self._assets, asset_id, media_kind="image", unavailable=f"{slot} image is no longer available"
        ).path

    def execute(
        self,
        generation: GenerationRecord,
        outputs: tuple[OutputAllocation, ...],
        session: JobSession,
    ) -> ExecutionOutcome:
        del session
        self.validate_params(generation.spec, contract_version=generation.contract_version)
        params = model_from_spec(generation.spec, "params", IcLoraMsrStoredParams)
        inputs = model_from_spec(generation.spec, "inputs", IcLoraMsrInputs)
        local_model_id = resolve_job_local_model_id(self._models_dir(), params.model)
        dest = Path(require_video_output(outputs).dest_path)
        audio_paths = {
            index + 1: require_existing_asset(
                self._assets,
                subject.audio.assetId,
                media_kind="audio",
                unavailable=f"Subject {index + 1} voice clip is no longer available",
            ).path
            for index, subject in enumerate(inputs.subjects)
            if subject.audio is not None
        }
        request = msr_generate_request(
            self._recipe,
            params,
            denoise_canvas(local_model_id, params, name=UNNAMED_RECIPE),
            subject_paths=tuple(
                self._image_path(subject.image.assetId, f"Subject {index + 1}")
                for index, subject in enumerate(inputs.subjects)
            ),
            scene_path=None if inputs.scene is None else self._image_path(inputs.scene.assetId, "Scene"),
            audio_paths=audio_paths,
        )
        try:
            result = self._generator.generate_msr_reserved(
                request,
                generation_id=generation.id,
                output_path=dest,
                local_model_id=local_model_id,
                seed=resolve_generation_seed(params.seed),
                allowance=spec_risk_allowance(generation.spec),
            )
        except Exception as exc:
            if is_cancel_exception(exc):
                raise GenerationCancelledError() from exc
            if isinstance(exc, HTTPError):
                raise capability_failed_from_http(exc) from exc
            raise
        if isinstance(result, IcLoraGenerateCancelledResponse):
            raise GenerationCancelledError()
        return ExecutionOutcome()
