"""Image presets: what a Create with AI image is for.

A preset steers a text-to-image prompt toward one kind of reference image. It has two parts:

- ``subject``: how the rewrite is told to expand the user's text, for the preset's kind of image.
- ``scaffold``: a fixed layout sentence added after the rewrite, so the layout holds even when
  nothing rewrites the prompt (no local Gemma, no Gemini key) and a rewrite can never drop it.

To add a preset, add its id to ``ImagePreset`` in ``api_types.py`` and one row here.
"""

from __future__ import annotations

from dataclasses import dataclass

from api_types import ImagePreset
from services.prompt_enhancement.system_prompt import OUTPUT_FORMAT_INSTRUCTION


@dataclass(frozen=True)
class ImagePresetSpec:
    subject: str
    scaffold: str


_SHEET = (
    "three panes side by side on one plain light grey studio background, with no text, no "
    "borders and no labels"
)

IMAGE_PRESETS: dict[ImagePreset, ImagePresetSpec] = {
    "msr-character": ImagePresetSpec(
        subject=(
            "The user describes one character. Write a character reference sheet: " + _SHEET + ". "
            "The left pane is the full-body front view, the middle pane is a large face close-up "
            "looking at the camera, and the right pane is the full-body back view. The same "
            "character appears in all three panes with the same face, hair, outfit and colors. "
            "Describe the face, hair, build, clothing, materials, colors and distinctive details, "
            "and keep the art style the user names. Add no scene, no other people and no props "
            "the user did not name."
        ),
        scaffold=(
            "Character reference sheet, " + _SHEET + ": full-body front view on the left, large "
            "face close-up in the middle, full-body back view on the right. The same character "
            "in all three panes. No other people."
        ),
    ),
    "msr-object": ImagePresetSpec(
        subject=(
            "The user describes one object or prop. Write an object reference sheet: " + _SHEET + ". "
            "Every pane shows the whole object, and it is the exact same object in all three: the "
            "left pane is the front view, the middle pane is a three-quarter view, and the right "
            "pane is the back or side view. Only the viewing angle changes. The shape, proportions, "
            "size, colors, materials, markings, wear and lighting stay identical in every pane. "
            "Each pane shows exactly one of the object: never a stack, a pair, a set or a second "
            "copy, even when the object usually comes with others. "
            "Do not redesign the object, add or remove parts, or zoom into a detail. State the "
            "object's fixed attributes once, in concrete words: the exact shape, specific color "
            "names, the materials, and any text or markings with where they sit. Then describe "
            "each pane with those same attributes. Add no scene, no table, no hands and no people."
        ),
        scaffold=(
            "Object reference sheet, " + _SHEET + ": the exact same object in all three panes, "
            "one single object per pane, whole and at the same size, front view on the left, "
            "three-quarter view in the middle, "
            "back or side view on the right. The same shape, proportions, colors, materials and "
            "markings in every pane; only the viewing angle changes. No people."
        ),
    ),
    "msr-clothing": ImagePresetSpec(
        subject=(
            "The user describes one outfit. Write a clothing reference sheet: " + _SHEET + ". "
            "The outfit is shown on an invisible ghost mannequin: the garments keep a worn shape, "
            "but no body, head, neck, hands or mannequin stand shows, so the video model never "
            "takes the sheet for a character. Show only the garments the user names, with no "
            "other clothes added under or around them. The left pane is the "
            "full-body front view, the middle pane is a large close-up of the fabric, collar and "
            "trims, and the right pane is the full-body back view. The same outfit appears in all "
            "three panes, with the same buttons, zips, pockets and seams in every pane. Describe "
            "every garment, shoes and accessories with cut, fabric, colors, patterns and "
            "fastenings. Add no scene and no face."
        ),
        scaffold=(
            "Clothing reference sheet on an invisible ghost mannequin, no body, head or hands "
            "visible, only the named garments, " + _SHEET + ": full-body "
            "front view on the left, large fabric close-up in the middle, full-body back view on "
            "the right. The same outfit in all three panes, with the same buttons, zips, pockets "
            "and seams in every pane."
        ),
    ),
    "msr-background": ImagePresetSpec(
        subject=(
            "The user describes a place. Write one wide establishing shot of the empty place, to "
            "be used as the background of a video: describe the foreground, the midground and the "
            "background, the time of day and the lighting, and keep the open space in the middle "
            "free for characters to stand in. Add no people, no animals and no text. If the user "
            "names an object that belongs in the place, keep it as part of the place."
        ),
        scaffold=(
            "Wide establishing shot of the empty place, with open space in the middle of the "
            "frame. No people, no animals, no text."
        ),
    ),
}


def build_image_preset_system_prompt(preset: ImagePreset) -> str:
    """System prompt for the text-to-image rewrite of a preset (Z-Image-Turbo)."""
    return (
        "You are a prompt engineer for Z-Image-Turbo, a fast text-to-image diffusion model. "
        + IMAGE_PRESETS[preset].subject
        + " Preserve the user's original subject and intent, and keep every item the user names. "
        "Copy the art style words the user wrote word for word, putting them first and repeating "
        "them at the end. Add no art style the user did not write. "
        "If the user wants text rendered in the image, keep it exact and put it in quotes. "
        + OUTPUT_FORMAT_INSTRUCTION
    )


def with_image_preset_scaffold(prompt: str, preset: ImagePreset | None) -> str:
    """The prompt with the preset's layout sentence after it. No preset: the prompt as is."""
    if preset is None:
        return prompt
    return f"{prompt.rstrip()} {IMAGE_PRESETS[preset].scaffold}"
