"""Resolve Explore asset ids to filesystem paths for EnhancePromptRequest."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from _routes._errors import HTTPError
from api_types import EnhancePromptRequest, KeyframeInput
from handlers.asset_handler import AssetHandler
from services.prompt_enhancement.msr_descriptions import ImageOrigin


def resolve_enhance_media_assets(
    assets: AssetHandler, req: EnhancePromptRequest
) -> EnhancePromptRequest:
    """Fill imagePath / lastImagePath / videoPath / imagePaths / keyframes from asset ids. No-op when ids are absent."""
    updates: dict[str, object] = {}
    if req.imageAssetId:
        updates["imagePath"] = _asset_path(assets, req.imageAssetId, "image")
        updates["imageAssetId"] = None
    if req.lastImageAssetId:
        updates["lastImagePath"] = _asset_path(assets, req.lastImageAssetId, "image")
        updates["lastImageAssetId"] = None
    if req.imageAssetIds:
        updates["imagePaths"] = [_asset_path(assets, asset_id, "image") for asset_id in req.imageAssetIds]
        updates["imageAssetIds"] = []
    if req.keyframeAssets:
        updates["keyframes"] = [
            KeyframeInput(
                imagePath=_asset_path(assets, keyframe.assetId, "image"),
                frameIndex=keyframe.frameIndex,
                strength=keyframe.strength,
            )
            for keyframe in req.keyframeAssets
        ]
        updates["keyframeAssets"] = []
    if req.videoAssetId:
        updates["videoPath"] = _asset_path(assets, req.videoAssetId, "video")
        updates["videoAssetId"] = None
    if not updates:
        return req
    return req.model_copy(update=updates)


@dataclass(frozen=True, slots=True)
class MsrReferences:
    """A Multiple Subject Reference run's images: subjects in slot order, then the scene."""

    subjects: list[str]
    scene: str | None
    # One per image, scene last: the Create with AI preset that made it, or None.
    origins: list[ImageOrigin | None]


def resolve_msr_references(
    assets: AssetHandler, subject_asset_ids: Sequence[str], scene_asset_id: str | None
) -> MsrReferences:
    """The paths and origins of a run's images. Desktop and Remote Describe both use this, so a
    preset-made reference keeps its role on either."""
    subjects = [_asset_path(assets, asset_id, "image") for asset_id in subject_asset_ids]
    scene = None if not scene_asset_id else _asset_path(assets, scene_asset_id, "image")
    ids = [*subject_asset_ids, *([scene_asset_id] if scene_asset_id else [])]
    return MsrReferences(subjects, scene, [assets.image_origin(asset_id) for asset_id in ids])


def _asset_path(assets: AssetHandler, asset_id: str, kind: Literal["image", "video"]) -> str:
    asset = assets.get_asset(asset_id)
    if asset.media_kind != kind:
        raise HTTPError(400, f"ASSET_NOT_{kind.upper()}")
    return asset.path
