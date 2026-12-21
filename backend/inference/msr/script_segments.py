"""Split an MSR script into its shots. Pure text, so the request models can validate with it.

``|`` separates shots. A shot can start with its length, such as "[3s]" or "[2.5 s]"; the tag
is read, then dropped. A part with no text after its tag is not a shot.
"""

from __future__ import annotations

import re

SEGMENT_SEPARATOR = "|"
_DURATION_TAG = re.compile(r"^\[\s*(\d+(?:\.\d+)?)\s*s\s*\]\s*", re.IGNORECASE)
NO_SHOTS_MESSAGE = "The script has no shots. Write at least one shot between the | separators."


def _tagged_segments(script: str) -> list[tuple[float | None, str]]:
    shots: list[tuple[float | None, str]] = []
    for part in script.split(SEGMENT_SEPARATOR):
        text = part.strip()
        match = _DURATION_TAG.match(text)
        seconds = float(match.group(1)) if match else None
        text = text[match.end():].strip() if match else text
        if text:
            shots.append((seconds if seconds and seconds > 0 else None, text))
    return shots


def split_segments(script: str) -> list[str]:
    """The non-empty parts of ``script`` between separators, without their length tags."""
    return [text for _, text in _tagged_segments(script)]


def segment_seconds(script: str) -> list[float | None]:
    """The length tag of each part of ``script``, or None for a part with no tag."""
    return [seconds for seconds, _ in _tagged_segments(script)]


def require_shots(script: str) -> str:
    """``script`` unchanged, or ``ValueError`` when it has text but no shot (`` | | ``, ``[3s] | [2s]``).

    An empty script is left to the caller's own "prompt is required" check.
    """
    if script.strip() and not split_segments(script):
        raise ValueError(NO_SHOTS_MESSAGE)
    return script
