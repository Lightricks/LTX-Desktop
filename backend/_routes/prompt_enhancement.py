"""Route handlers for /api/enhance-prompt and /api/prompt-enhancer."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api_types import (
    OfferingId,
    DescribeMsrReferencesRequest,
    DescribeMsrReferencesResponse,
    EnhanceMsrScriptRequest,
    EnhanceMsrScriptResponse,
    EnhancePromptRequest,
    EnhancePromptResponse,
    PromptEnhancerStatusResponse,
)
from app_handler import AppHandler
from services.prompt_enhancement.resolve_enhance_assets import (
    resolve_enhance_media_assets,
    resolve_msr_references,
)
from state import get_state_service

router = APIRouter(prefix="/api", tags=["prompt-enhancement"])


@router.get("/prompt-enhancer", response_model=PromptEnhancerStatusResponse)
def route_prompt_enhancer(
    model: OfferingId | None = None,
    handler: AppHandler = Depends(get_state_service),
) -> PromptEnhancerStatusResponse:
    """GET /api/prompt-enhancer."""
    return handler.prompt_enhancement.status(prefer_gemini=False, model=model)


@router.post("/enhance-prompt", response_model=EnhancePromptResponse)
def route_enhance_prompt(
    req: EnhancePromptRequest,
    handler: AppHandler = Depends(get_state_service),
) -> EnhancePromptResponse:
    """POST /api/enhance-prompt."""
    return handler.prompt_enhancement.enhance(
        resolve_enhance_media_assets(handler.assets, req)
    )


@router.post("/msr/describe-references", response_model=DescribeMsrReferencesResponse)
def route_describe_msr_references(
    req: DescribeMsrReferencesRequest,
    handler: AppHandler = Depends(get_state_service),
) -> DescribeMsrReferencesResponse:
    """POST /api/msr/describe-references: write the Descriptions block from the reference images."""
    references = resolve_msr_references(handler.assets, req.subjectAssetIds, req.sceneAssetId)
    return handler.prompt_enhancement.describe_msr_references(req, references)


@router.post("/msr/enhance-script", response_model=EnhanceMsrScriptResponse)
def route_enhance_msr_script(
    req: EnhanceMsrScriptRequest,
    handler: AppHandler = Depends(get_state_service),
) -> EnhanceMsrScriptResponse:
    """POST /api/msr/enhance-script: rewrite the script of a Multiple Subject Reference run."""
    return handler.prompt_enhancement.enhance_msr_script(req)
