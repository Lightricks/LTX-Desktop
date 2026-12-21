"""MSR reference stills: the scene cover keeps training parity and bounded memory.

Each test names the bug it catches.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from inference.msr.reference_images import fit_reference


def _resize_then_crop(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """The cover the MSR training recipe uses: resize the whole picture, then crop the centre."""
    src_h, src_w = int(image.shape[-2]), int(image.shape[-1])
    scale = max(height / src_h, width / src_w)
    new_h, new_w = math.ceil(src_h * scale), math.ceil(src_w * scale)
    resized = F.interpolate(image, size=(new_h, new_w), mode="bilinear", align_corners=False)
    top, left = (new_h - height) // 2, (new_w - width) // 2
    return resized[:, :, top : top + height, left : left + width]


def _picture(height: int, width: int) -> torch.Tensor:
    coarse = torch.rand(1, 3, max(1, height // 16), max(1, width // 16), generator=torch.Generator().manual_seed(0))
    return F.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)


@pytest.mark.parametrize(
    ("source", "target"),
    [
        ((1080, 1920), (704, 1280)),
        ((1024, 1024), (704, 1280)),
        ((3000, 2000), (704, 1280)),
        ((512, 768), (704, 1280)),
        ((1920, 1080), (1280, 704)),
        ((577, 1001), (576, 1024)),
    ],
)
def test_scene_cover_matches_a_resize_then_crop(source: tuple[int, int], target: tuple[int, int]) -> None:
    # Bug caught: bounding the cover's memory shifts or resamples the scene the LoRA was trained on.
    image = _picture(*source)

    fitted = fit_reference(image, *target, is_scene=True)

    torch.testing.assert_close(fitted, _resize_then_crop(image, *target), atol=1e-5, rtol=0)


def test_an_extreme_aspect_scene_never_builds_the_full_resize() -> None:
    # Bug caught: a 4096x1 scene on a 1280x704 canvas resizes to 2,883,584x704 first (~22.7 GiB).
    image = _picture(1, 4096)

    fitted = fit_reference(image, 704, 1280, is_scene=True)

    assert tuple(fitted.shape) == (1, 3, 704, 1280)
    assert torch.isfinite(fitted).all()
