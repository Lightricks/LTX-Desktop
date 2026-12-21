"""Fit a reference still to the target canvas the way the MSR LoRA was trained.

A subject keeps its whole picture. A scene fills the canvas and loses its overflow. Both rules
are fixed by the training recipe, so there is no option for them.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

# A picture whose width over height is at or above this is landscape, at or below the inverse
# is portrait, and anything between is square.
_LANDSCAPE_RATIO = 1.25
_PORTRAIT_RATIO = 0.8


def _aspect_family(width: int, height: int) -> str:
    ratio = width / height
    if ratio >= _LANDSCAPE_RATIO:
        return "landscape"
    if ratio <= _PORTRAIT_RATIO:
        return "portrait"
    return "square"


def _cover(image: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Scale to cover the target, then crop the centre. ``image`` is ``(1, C, H, W)``.

    Samples only the output pixels: the same points as a bilinear resize of the whole picture
    to the covering size followed by a centre crop, without building that resize. It can be
    huge: a 4096x1 scene covering a 1280x704 canvas would scale to 2,883,584x704 (about
    22.7 GiB as RGB float32). Memory is bounded by the output instead.
    """
    src_h, src_w = int(image.shape[-2]), int(image.shape[-1])
    scale = max(height / src_h, width / src_w)
    new_h, new_w = math.ceil(src_h * scale), math.ceil(src_w * scale)
    top, left = (new_h - height) // 2, (new_w - width) // 2

    def axis(size: int, offset: int, new: int, src: int) -> torch.Tensor:
        # Source pixel of each output pixel, as F.interpolate(align_corners=False) maps it,
        # then normalised for grid_sample(align_corners=False). Border padding clamps like it.
        # Computed in float64 on the CPU: MPS has no float64.
        index = torch.arange(size, dtype=torch.float64)
        source = (index + offset + 0.5) * (src / new) - 0.5
        return ((2 * source + 1) / src - 1).to(device=image.device, dtype=image.dtype)

    ys = axis(height, top, new_h, src_h)
    xs = axis(width, left, new_w, src_w)
    grid = torch.stack(torch.meshgrid(ys, xs, indexing="ij")[::-1], dim=-1).unsqueeze(0)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)


def fit_reference(
    image: torch.Tensor,
    height: int,
    width: int,
    *,
    is_scene: bool,
    source_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """``image`` is ``(1, C, H, W)`` in [0, 1]. Returns ``(1, C, height, width)`` in [0, 1].

    A subject of a similar shape that is larger than the canvas is covered and cropped. Any
    other subject is shrunk or grown to fit whole and centred on white. Growing is allowed
    only inside the same shape family, so a small portrait on a landscape canvas stays whole.
    ``source_size`` is the ``(width, height)`` of the original file when ``image`` was shrunk;
    the rounding of a shrink can move a 5:4 picture across a family boundary.
    """
    src_h, src_w = int(image.shape[-2]), int(image.shape[-1])
    if is_scene:
        return _cover(image, height, width)
    if (src_h, src_w) == (height, width):
        return image
    family_w, family_h = source_size if source_size is not None else (src_w, src_h)
    same_family = _aspect_family(family_w, family_h) == _aspect_family(width, height)
    source_is_smaller = src_w <= width and src_h <= height
    if same_family and not source_is_smaller:
        return _cover(image, height, width)

    scale = min(width / src_w, height / src_h)
    fit_w = max(1, min(width, round(src_w * scale)))
    fit_h = max(1, min(height, round(src_h * scale)))
    resized = F.interpolate(image, size=(fit_h, fit_w), mode="bilinear", align_corners=False)
    canvas = torch.ones((1, int(image.shape[1]), height, width), dtype=image.dtype, device=image.device)
    top, left = (height - fit_h) // 2, (width - fit_w) // 2
    canvas[:, :, top : top + fit_h, left : left + fit_w] = resized
    return canvas
