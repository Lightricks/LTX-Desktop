"""The Descriptions of a Multiple Subject Reference run: Fill's reply in, the run's text out.

Fill asks the model once, for every image it is sent, and gets one line per image plus a style
line. The code maps each line to its image by number and keeps no role word or style in it: the
user picks each subject's role, the style is its own field, and the run's text is composed from
them when the video is generated (``compose_msr_descriptions``).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from api_types import MsrRole

logger = logging.getLogger(__name__)



PLACEHOLDER = "describe this image here."
TEXTURE_TAG = "realistic texture"


@dataclass(frozen=True)
class ImageOrigin:
    """How a reference image was made in the app: its Create with AI preset, if any, and prompt."""

    preset: str | None
    prompt: str


# The role each Create with AI preset makes. Clothing is an object: a character wears it.
_PRESET_ROLE: dict[str, MsrRole] = {
    "msr-character": "character",
    "msr-object": "object",
    "msr-clothing": "object",
}
_PRESET_KIND = {
    "msr-character": "a character",
    "msr-object": "an object",
    "msr-clothing": "clothing for a character to wear",
    "msr-background": "the place",
}


def origin_role(origin: ImageOrigin | None) -> MsrRole | None:
    """The role the image's preset fixes, or None for an upload or a preset with no role."""
    return None if origin is None or origin.preset is None else _PRESET_ROLE.get(origin.preset)


def origin_note(number: int, origin: ImageOrigin | None) -> str:
    """A hint from the prompt that made image ``number``. A small model misreads a girl as a boy,
    a frisbee as a button and a raincoat on a mannequin as a person; the prompt says what it is."""
    if origin is None or not origin.prompt.strip():
        return ""
    kind = _PRESET_KIND.get(origin.preset or "")
    made = f"made as {kind} " if kind else "made "
    note = f' Image {number} was {made}from this description: "{origin.prompt.strip()}".'
    note += " Keep its kind, gender, age and colors as that description says."
    if origin.preset == "msr-clothing":
        note += f" For Image {number} describe the garments only, never the mannequin or a person."
    return note


# --- Fill's reply ----------------------------------------------------------------------------

_IMAGE_LINE = re.compile(r"^Image\s*(\d+)\s*[a-z]*\s*[:.\-]\s*(.*)$", re.IGNORECASE)
_STYLE_LINE = re.compile(r"^(?:art\s+)?style\s*:\s*(.+)$", re.IGNORECASE)
_REPEATED_LABEL = re.compile(r"^(?:image\s*\d*\s*[a-z]*\s*:\s*)+", re.IGNORECASE)
_ROLE_WORD = re.compile(r"^(?:character|object|scene)\b\s*[,:]?\s*", re.IGNORECASE)
# A slot the template asks for that the image lacks: the model writes "none" or "no accessories".
_FILLER = re.compile(r"^(?:none|n/?a)\b.*$|^no\s+\w[\w\s-]*$", re.IGNORECASE)
# Template words copied into the line, and a line that repeats its own label.
_LEAK = re.compile(r"\b(?:style|uniform)\s+tag\b|^image\s*\d+$", re.IGNORECASE)
# A subject has no light: its light is the reference sheet's backdrop ("natural studio light"),
# which would light the whole video. The scene sets the light.
_SUBJECT_LIGHT = re.compile(r"\b(?:light|lighting|lit|backdrop|background)$", re.IGNORECASE)
# A style item ends in "style", glued too ("feature-filmstyle"); "photorealism" alone is one too.
# Only the item's end counts: "a Zorro-style eye mask" is a detail, not a style.
_STYLE_ITEM = re.compile(r"style$|\bfeature-film$|^photoreal", re.IGNORECASE)
_TEXTURE_ITEM = re.compile(r"\btexture$", re.IGNORECASE)
# The local model names one look many ways ("gritty portrait style" for a photo). Each known look
# gets one name, checked in this order; a look not listed keeps the model's words.
_LOOKS = (
    (re.compile(r"clay|stop[- ]?motion|plasticine", re.IGNORECASE), "stop-motion clay animation style"),
    (re.compile(r"anime|manga", re.IGNORECASE), "anime style"),
    (re.compile(r"\b3d\b|\bcgi\b|animated feature|feature-film", re.IGNORECASE), "3D animated feature-film style"),
    (
        re.compile(r"photo|cinematic|realis|live[- ]action|film still|portrait|gritty", re.IGNORECASE),
        "photorealistic cinematic style",
    ),
)


def _look(style: str) -> str:
    style = style.strip().rstrip(" .")
    return next((name for pattern, name in _LOOKS if pattern.search(style)), style)


def _items(text: str) -> list[str]:
    return [item.strip() for item in text.strip().rstrip(" .").split(",") if item.strip()]


@dataclass(frozen=True)
class FilledImage:
    """One image's line, with no label, role word or style, and the style item it carried."""

    body: str
    style: str | None


def clean_body(text: str, *, is_scene: bool) -> FilledImage:
    """The line of one image without its label, its role word, filler, its light (a subject's)
    and its style and texture items. An empty line gives the placeholder."""
    previous = None
    while text != previous:
        previous = text
        text = _ROLE_WORD.sub("", _REPEATED_LABEL.sub("", text.strip()))
        text = re.sub(r"^[\s:,]+", "", text)
    style: str | None = None
    kept: list[str] = []
    for item in _items(text):
        if _STYLE_ITEM.search(item):
            style = style or item
        elif _TEXTURE_ITEM.search(item) or _FILLER.match(item) or _LEAK.search(item):
            continue
        elif not is_scene and _SUBJECT_LIGHT.search(item):
            continue
        else:
            kept.append(item)
    return FilledImage(body=", ".join(kept) if kept else PLACEHOLDER, style=style)


@dataclass(frozen=True)
class FilledDescriptions:
    """Fill's reply: one body per image sent, in the order sent, and the run's style."""

    bodies: list[str]
    style: str | None


def parse_fill_reply(reply: str, count: int, *, scene_index: int | None) -> FilledDescriptions:
    """One body per image, by the number the line gives, whatever the order of the lines.

    ``scene_index`` is the 0-based position of the scene among the images, if one was sent. An
    image with no line gets the placeholder. The style is the reply's ``Style:`` line, else the
    style item most lines carry.
    """
    texts: dict[int, str] = {}
    style_line: str | None = None
    for raw in reply.replace("**", "").splitlines():
        line = raw.strip().lstrip("-*• ").strip()
        image = _IMAGE_LINE.match(line)
        if image is not None:
            index = int(image.group(1)) - 1
            if 0 <= index < count and index not in texts:
                texts[index] = image.group(2)
            continue
        style = _STYLE_LINE.match(line)
        if style is not None and style_line is None:
            style_line = style.group(1)
    if not texts and count == 1:
        # One image: the model sometimes answers with the bare line and no label.
        bare = next((line.strip() for line in reply.replace("**", "").splitlines() if line.strip()), "")
        if bare and _STYLE_LINE.match(bare) is None:
            texts[0] = bare
    filled = [clean_body(texts.get(index, ""), is_scene=index == scene_index) for index in range(count)]
    missing = [index + 1 for index in range(count) if index not in texts]
    if missing:
        logger.warning("Fill reply has no line for image(s) %s (%d chars)", missing, len(reply))
    carried = [image.style for image in filled if image.style is not None]
    chosen = style_line or (max(carried, key=carried.count) if carried else None)
    return FilledDescriptions(
        bodies=[image.body for image in filled],
        style=_look(chosen) if chosen else None,
    )


# --- The run's text ----------------------------------------------------------------------------

_TEXT_LINE = re.compile(r"^\s*Image\s*(\d+)\s*:\s*(.*)$", re.IGNORECASE)
_SCENE_BODY = re.compile(r"^Scene\s*(?:[,:]\s*|$)", re.IGNORECASE)
_WEARS = re.compile(
    r"\bImage\s*(\d+)\s*,?\s*(?:is\s+)?(?:wearing|wears|dressed in|puts on)\s+Image\s*(\d+)(?!\d)",
    re.IGNORECASE,
)


def _bare(body: str, style: str | None) -> list[str]:
    """``body``'s items without a role word or the tags the composed line adds itself."""
    items = _items(_ROLE_WORD.sub("", body.strip()))
    tags = {TEXTURE_TAG, *([style.strip().rstrip(" .").lower()] if style else [])}
    while items and items[-1].lower() in tags:
        items.pop()
    return items


def _garment_words(items: list[str]) -> list[str]:
    # Fill gives every object a shape ("rectangular shape"); worn, it only adds noise.
    return [item for item in items if not re.search(r"\bshape\b", item, re.IGNORECASE) and not _STYLE_ITEM.search(item)]


def compose_msr_descriptions(
    text: str,
    roles: Sequence[MsrRole],
    style: str | None,
    script: str,
) -> str:
    """The Descriptions the run reads, from the user's text, the subjects' roles and the style.

    Each subject line gets its role word, the scene line keeps "Scene", and every image line
    ends with the style once and the texture tag. A subject the script dresses in an object
    ("Image 1 wearing Image 3") carries the garment in its own line: a garment only in its own
    line lands on whoever is nearest, or on no one. Other lines (voices) pass through.
    """
    style = style.strip().rstrip(" .") if style and style.strip() else None
    subjects: dict[int, list[str]] = {}
    out: list[tuple[int | None, str]] = []
    for raw in text.splitlines():
        match = _TEXT_LINE.match(raw)
        if match is None:
            if raw.strip():
                out.append((None, raw.strip()))
            continue
        number, body = int(match.group(1)), match.group(2)
        if _SCENE_BODY.match(body):
            items = _bare(_SCENE_BODY.sub("", body), style)
            if items:
                out.append((None, f"Image {number}: Scene, {', '.join([*items, *([style] if style else []), TEXTURE_TAG])}."))
            continue
        items = _bare(body, style)
        if items and number not in subjects:
            subjects[number] = items
            out.append((number, ""))

    def role_of(number: int) -> MsrRole:
        return roles[number - 1] if 0 < number <= len(roles) else "character"

    worn: dict[int, list[tuple[int, str]]] = {}
    for wearer, garment in ((int(a), int(b)) for a, b in _WEARS.findall(script)):
        if wearer not in subjects or role_of(garment) != "object":
            continue
        typed = any(re.match(rf"wearing Image {garment}(?!\d)", item, re.IGNORECASE) for item in subjects[wearer])
        if typed or garment in [g for g, _ in worn.get(wearer, [])]:
            continue
        words = _garment_words(subjects.get(garment, []))
        worn.setdefault(wearer, []).append((garment, f"wearing Image {garment}{', ' + ', '.join(words) if words else ''}"))

    lines: list[str] = []
    for number, line in out:
        if number is None:
            lines.append(line)
            continue
        items = [
            role_of(number).capitalize(),
            *subjects[number],
            *(item for _, item in worn.get(number, [])),
            *([style] if style else []),
            TEXTURE_TAG,
        ]
        lines.append(f"Image {number}: {', '.join(items)}.")
    return "\n".join(lines)
