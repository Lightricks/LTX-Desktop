"""Enhance for a Multiple Subject Reference script: the model frames, the code assembles.

The script names the reference images by number and carries the spoken lines in quotes, and its
``|`` marks where each shot starts. The model never rewrites the script: a script with shots
gets one framing per shot (``parse_framings`` / ``assemble_framed_script``), and a one-line idea
gets a numbered shot list (``parse_shot_list`` / ``assemble_shot_list``). The user's words and
spoken lines are kept as typed.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

logger = logging.getLogger(__name__)

MAX_SPLIT_SHOTS = 6

_QUOTE = re.compile(r"\"([^\"]+)\"|“([^”]+)”")


def _quotes(text: str) -> list[str]:
    return [(a or b).strip() for a, b in _QUOTE.findall(text)]


def _plain(text: str) -> str:
    """The text's words, lowercased, one space apart: punctuation and case aside."""
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


_SPEECH_VERB = r"(?:says?|said|asks?|shouts?|yells?|replies|whispers?|adds|answers)"


def _said_unquoted(line: str, original: str) -> bool:
    """The user wrote this line, unquoted, right after a speech verb ('says nice ride')."""
    said = r"\b(?:says?|said|asks?|shouts?|yells?|replies|whispers?)"
    return bool(_plain(line)) and re.search(rf"{said} {re.escape(_plain(line))}\b", _plain(original)) is not None


def _restore_quotes(text: str, originals: list[str]) -> str:
    """``text`` with the inside of its i-th quoted span replaced by ``originals[i]``."""
    spans = iter(originals)

    def put_back(match: re.Match[str]) -> str:
        original = next(spans)
        return f"\u201c{original}\u201d" if match.group(2) is not None else f'"{original}"'

    return _QUOTE.sub(put_back, text)


_ROSTER_LINE = re.compile(r"^\s*((?:Image|Audio)\s*\d+)\s*:\s*(.+)$", re.IGNORECASE)
_ROLE_WORD = re.compile(r"\s*(character|object|scene)\s*,\s*", re.IGNORECASE)


def msr_roster(descriptions: str, roles: Sequence[str] | None = None) -> str:
    """A short who-is-who list from the Descriptions: the label and its first words.

    A small model copies a long description into the script, so it sees only the first two
    parts of each line, such as 'Image 1: Kangaroo, cartoonish 3D kangaroo warrior'.
    """
    lines: list[str] = []
    for raw in descriptions.splitlines():
        match = _ROSTER_LINE.match(raw)
        if match is None:
            continue
        # The role word is for the video model. A small model copies it as a name ("Character cat").
        body = match.group(2)
        role = _ROLE_WORD.match(body)
        body = body[role.end():] if role else body
        head = ", ".join(part.strip() for part in body.split(",")[:2])
        number = int(re.sub(r"\D", "", match.group(1)))
        if role is not None and role.group(1).lower() == "scene":
            head = f"the place, {head}"
        elif match.group(1).lower().startswith("image") and (
            (role is not None and role.group(1).lower() == "object")
            or (roles is not None and 0 < number <= len(roles) and roles[number - 1] == "object")
        ):
            # A thing is not placed like a character or framed in a two-shot.
            head = f"a thing, {head}"
        lines.append(f"{match.group(1).title()}: {head[:70].rstrip(' ,')}")
    return "\n".join(lines)


def _words(text: str) -> list[str]:
    # "the penguin's face" names the penguin.
    return [re.sub(r"'s?$", "", word) for word in re.findall(r"[a-z0-9']+", text.lower())]


_SAY = (
    r"(?:says?|replies|replied|asks?|shouts?|answers?|whispers?|yells?|adds?|growls?|blurts?"
    r"|mumbles?|murmurs?|calls?|cries)"
)
_GENERIC = {"anthropomorphic", "character", "small", "big", "young", "old", "the", "a", "an", "cartoon"}


def _speaker_names(descriptions: str) -> dict[int, set[str]]:
    """The words that name each character image, from the first part of its Descriptions line.

    A line may start with the role word, as in 'Image 4: Character, octopus, ...'; the name is
    then the part after it.
    """
    names: dict[int, set[str]] = {}
    pattern = r"^\s*Image\s+(\d+)\s*:\s*(?:character\s*,\s*)?([^,\n]+)"
    for match in re.finditer(pattern, descriptions, re.IGNORECASE | re.MULTILINE):
        head = match.group(2).strip().lower()
        if head.startswith(("object", "scene")):
            continue
        words = {w for w in _words(head) if w not in _GENERIC and len(w) > 2}
        if words:
            names[int(match.group(1))] = words
    return names


def _voice_owners(descriptions: str) -> dict[str, str]:
    """Audio number -> the image it belongs to, from 'Audio N: ..., belongs only to Image M.'"""
    pattern = r"^\s*Audio\s+(\d+)\s*:.*?belongs only to Image\s+(\d+)"
    return dict(re.findall(pattern, descriptions, re.IGNORECASE | re.MULTILINE))


def _speakers_as_images(text: str, owners: dict[str, str]) -> str:
    """'Audio 1 says' becomes 'Image 2 says': a voice clip is not a character."""
    # 'says, Audio 1, "Hi"' names the clip as an aside; the line needs no label.
    text = re.sub(r"\s*,?\s*\bAudio\s+\d+\s*,?\s*(?=[\"“])", " ", text, flags=re.IGNORECASE)
    # "Audio 2 plays, and Image 1 nods": a clip is not an event in the shot.
    text = re.sub(r"\bAudio\s+\d+\s+plays\s*,?\s*(?:and\s+)?", "", text, flags=re.IGNORECASE)
    if not owners:
        return text
    speaking = re.compile(r"\bAudio\s+(\d+)(?=\s+(?:[a-z,']+\s+){0,3}?" + _SAY + r"\b)", re.IGNORECASE)
    pieces = re.split(r'("[^"]*")', text)
    return "".join(
        piece if piece.startswith('"')
        else speaking.sub(lambda m: f"Image {owners[m.group(1)]}" if m.group(1) in owners else m.group(0), piece)
        for piece in pieces
    )


def _name_speakers(text: str, descriptions: str) -> str:
    """'the (samurai) penguin' becomes 'Image 1' when only Image 1 is the penguin."""
    owners: dict[str, list[int]] = {}
    for number, names in _speaker_names(descriptions).items():
        for name in names:
            owners.setdefault(name, []).append(number)
    unique = {name: numbers[0] for name, numbers in owners.items() if len(numbers) == 1}
    if not unique:
        return text
    names = "|".join(sorted(map(re.escape, unique), key=len, reverse=True))
    speaking = re.compile(r"\bthe\s+(?:(?!(?:and|or|with|of|to|in|on|by|near)\b)[a-z-]+\s+){0,2}?(" + names + r")\b(?!-)", re.IGNORECASE)

    def label(match: re.Match[str]) -> str:
        # "Image 1 the penguin says" already has its label.
        if re.search(r"Image\s+\d+\s*,?\s*$", match.string[: match.start()]):
            return match.group(0)
        return f"Image {unique[match.group(1).lower()]}"

    pieces = re.split(r'("[^"]*")', text)
    return "".join(piece if piece.startswith('"') else speaking.sub(label, piece) for piece in pieces)


def _listed_images(descriptions: str) -> list[int]:
    return [int(n) for n in re.findall(r"^\s*Image\s+(\d+)\s*:", descriptions, re.IGNORECASE | re.MULTILINE)]


def _with_tag(part: str, seconds: float | None) -> str:
    bare = re.sub(r"^\[[^\]]*\]\s*", "", part.strip())
    return f"[{seconds:g}s] {bare}" if seconds else bare


# --- Constrained Enhance --------------------------------------------------------------------
# A script that already has shots keeps every word the user wrote. The model writes only the
# camera framing of each shot, and the script is assembled here, so no action, line or shot can
# be lost or moved by the rewrite.

# The shot opens with its own framing: 'close-up of Image 2', 'an extreme wide shot'.
_USER_FRAMING = re.compile(
    r"^(?:an?\s+)?(?:(?:extreme|medium|wide|full|long|tight|side|low-angle|high-angle|low|high|"
    r"establishing|reaction|tracking|static|aerial|insert|two|front|back)\s+){0,3}"
    r"(?:close-?\s?up|shot|two-shot|insert|over-the-shoulder)\b",
    re.IGNORECASE,
)
_CAMERA_PREFIX = re.compile(
    r"^\s*(?:the camera (?:axis )?(?:stays|remains) fixed[.,]?\s*|the camera cuts to\s+(?:a new shot\.\s*)?)",
    re.IGNORECASE,
)
_FRAMING_LINE = re.compile(r"^\s*(\d+)\s*[.:)]\s*(.+?)\s*$")
_FRAMING_WORD = re.compile(r"close-?\s?up|shot|insert|over-the-shoulder|two-shot", re.IGNORECASE)
_MAX_FRAMING_WORDS = 25


def build_msr_script_system_prompt() -> str:
    return (
        "You plan the camera shots of a short video. The user turn gives either numbered Shots, "
        "already written, or a short Idea. Answer with numbered lines, each as '<number>. "
        "<framing> | <action>', and nothing else. For Shots, write exactly one line per shot, with "
        "the shot's own number, and name its action in at most five words. For an Idea, write 2 to "
        f"{MAX_SPLIT_SHOTS} shots in the idea's order; each action is one plain sentence of what "
        "happens in that shot, using the Image numbers; add no character, object, action or "
        "speech, and a line the idea quotes goes in one shot, word for word, in quotes, after the "
        "speaker and 'says'. Keep the idea's details about things and places in the actions: where "
        "a thing is and its state stay as the idea says, so a sword stuck in the floor is shown "
        "stuck in the floor before anyone pulls it out. The framing is the shot size or angle and who it shows, using the "
        "Image numbers from the list: the first shot is 'wide shot matching Image N', with N the "
        "place, then where EVERY character of the list stands, such as 'Image 1 is on the left and "
        "Image 2 is on the right', so no shot opens on an empty place; a character speaking or "
        "reacting is 'close-up of Image N'; two characters together are 'medium two-shot of Image "
        "1 and Image 2', never a character and a thing; a thing is 'insert close-up of' the thing, "
        "or is in a character's hands. A framing never describes an action and never holds dialogue. "
        "Example. The user turn: 'Who is who: Image 1: girl, child. Image 2: dog, adult. Image 3: "
        "the place, park. Idea: the girl throws a ball, the dog catches it and she says \"Good "
        "boy.\"'. Your answer: '1. wide shot matching Image 3, Image 1 is on the left and Image 2 "
        "is on the right | Image 1 throws a ball across the grass 2. side medium shot of Image 2 | "
        "Image 2 leaps and catches the ball in its mouth 3. close-up of Image 1 | Image 1 smiles "
        "and says \"Good boy.\"'."
    )


def msr_script_request(
    original: str, descriptions: str, seconds: float | None = None, roles: Sequence[str] | None = None
) -> str:
    """The user turn: the roster, then the script's shots, or the idea when it has one shot."""
    from inference.msr.prompt_relay import split_segments

    shots = split_segments(original)
    length = f"Clip length: {seconds:g} seconds.\n\n" if seconds else ""
    body = (
        "Shots: " + " ".join(f"{index}. {text}" for index, text in enumerate(shots, start=1))
        if len(shots) > 1
        else f"Idea: {original.strip()}"
    )
    return f"{length}Who is who:\n{msr_roster(descriptions, roles) or '(none)'}\n\n{body}"


def script_reply_start() -> str:
    return "1."


def _scene_number(descriptions: str) -> str | None:
    scene = re.search(r"^\s*Image\s+(\d+)\s*:\s*Scene\b", descriptions, re.IGNORECASE | re.MULTILINE)
    return scene.group(1) if scene else None


def _clean_framing(text: str, listed: list[int], scene: str | None = None) -> str | None:
    text = _CAMERA_PREFIX.sub("", text.replace("**", "").strip().strip("'").rstrip(" .,"))
    text = re.sub(r"^(?:an?|the)\s+", "", text, flags=re.IGNORECASE)
    if not text or '"' in text or "“" in text or len(text.split()) > _MAX_FRAMING_WORDS:
        return None
    if not _FRAMING_WORD.search(text):
        return None
    if listed and any(int(number) not in listed for number in re.findall(r"Image\s+(\d+)", text)):
        return None
    # The place is what a wide shot matches, never what a close-up shows.
    if scene and re.search(rf"(?<!matching )Image\s+{scene}\b", text, re.IGNORECASE):
        return None
    return text


def parse_shot_lines(reply: str, descriptions: str = "") -> list[tuple[int, str | None, str]]:
    """(number, framing, action) per numbered line of the reply. The framing is None where it
    is missing or unusable; the action is empty where the line has none."""
    listed = _listed_images(descriptions)
    scene = _scene_number(descriptions)
    # A small model may answer on one line: '1. wide shot | ... 2. close-up of Image 2 | ...'.
    flat = re.sub(r"\s+(?=\d+\s*[.:)]\s)", "\n", reply.replace("**", "").strip())
    lines: list[tuple[int, str | None, str]] = []
    for line in flat.splitlines():
        match = _FRAMING_LINE.match(line)
        if match is None:
            continue
        framing, separator, action = match.group(2).partition("|")
        if not separator and not _FRAMING_WORD.search(framing):
            framing, action = "", framing
        # A line may end with the next number ('... string 3.') or a stray separator.
        action = re.sub(r"\s+\d+\s*[.:)]\s*$", "", action.replace("|", " "))
        action = re.sub(r"\s+", " ", action).strip().strip("'").rstrip(" .")
        framed = _clean_framing(framing, listed, scene) if framing.strip() else None
        lines.append((int(match.group(1)), framed, action))
    return lines


def framings_by_shot(lines: list[tuple[int, str | None, str]], count: int) -> list[str | None]:
    """One framing per shot of a script with ``count`` shots, by the number each line gives."""
    framings: list[str | None] = [None] * count
    for number, framing, _ in lines:
        if 0 < number <= count and framings[number - 1] is None:
            framings[number - 1] = framing
    return framings


def shot_list(lines: list[tuple[int, str | None, str]]) -> list[tuple[str | None, str]]:
    """(framing, action) per line with an action, in order, at most ``MAX_SPLIT_SHOTS``."""
    return [(framing, action) for _, framing, action in lines if action][:MAX_SPLIT_SHOTS]


def _article(framing: str) -> str:
    return "an" if re.match(r"[aeiou]", framing, re.IGNORECASE) else "a"


def _clause(text: str) -> str:
    return text if text.startswith("Image") or not text else text[0].lower() + text[1:]


def _assemble(texts: list[str], tags: list[float | None], framings: Sequence[str | None], descriptions: str) -> str:
    scene = re.search(r"^\s*Image\s+(\d+)\s*:\s*Scene\b", descriptions, re.IGNORECASE | re.MULTILINE)
    shots: list[str] = []
    for index, raw in enumerate(texts):
        text = _CAMERA_PREFIX.sub("", raw).strip()
        own = _USER_FRAMING.match(text) is not None
        framing = framings[index] if index < len(framings) else None
        if index == 0:
            if framing is None:
                framing = f"wide shot matching Image {scene.group(1)}" if scene else "wide shot"
            body = f"The camera axis stays fixed, {_clause(text) if own else f'{framing}, {_clause(text)}'}"
        else:
            if own:
                text = re.sub(r"^(?:an?|the)\s+", "", text, flags=re.IGNORECASE)
                body = f"The camera cuts to {_article(text)} {_clause(text)}"
            else:
                framing = framing or "medium shot"
                body = f"The camera cuts to {_article(framing)} {framing}, {_clause(text)}"
        shots.append(_with_tag(body, tags[index] if index < len(tags) else None))
    return " | ".join(shots)


def _even_tags(count: int, seconds: float | None) -> list[float | None]:
    if not seconds or not count:
        return [None] * count
    # Half seconds, and the last shot takes what is left, so the lengths add up to the clip:
    # 10 s over 3 shots is [3, 3, 4], not three 3.5 s shots that ask for 10.5 s.
    share = int(seconds / count * 2) / 2 or 0.5
    last = seconds - share * (count - 1)
    return [*([share] * (count - 1)), last if last > 0 else share]


def _labelled(text: str, descriptions: str) -> str:
    return _name_speakers(_speakers_as_images(text, _voice_owners(descriptions)), descriptions).strip().rstrip(" .")


def assemble_framed_script(
    original: str, framings: Sequence[str | None], seconds: float | None = None, descriptions: str = ""
) -> str:
    """The user's shots, worded as written, each opened with its camera framing.

    A shot that already names its framing ('close-up of Image 2, she ...') keeps it. A shot
    with no usable framing from the model gets a plain default.
    """
    from inference.msr.prompt_relay import segment_seconds, split_segments

    texts = [_labelled(text, descriptions) for text in split_segments(original)]
    tags = segment_seconds(original)
    if all(tag is None for tag in tags):
        tags = _even_tags(len(texts), seconds)
    return _assemble(texts, tags, framings, descriptions)


# --- One-line idea: a numbered shot list ---------------------------------------------------
# A line the user quoted must come back word for word, no image number may be made up and no
# speech may be invented; else the idea stays one framed shot.


def assemble_shot_list(
    original: str, shots: list[tuple[str | None, str]], seconds: float | None = None, descriptions: str = ""
) -> str | None:
    """The idea as a framed script, or None when the list breaks a rule (see above)."""
    if len(shots) < 2:
        return None
    texts = [_labelled(action, descriptions) for _, action in shots]
    joined = " | ".join(texts)
    listed = _listed_images(descriptions)
    if listed and any(int(number) not in listed for number in re.findall(r"Image\s+(\d+)", joined)):
        return None
    wanted = _quotes(original)
    if len(_quotes(joined)) != len(wanted):
        # A line the user never wrote is dropped with its speech verb; the action stays.
        plain_wanted = {_plain(line) for line in wanted}
        for line in _quotes(joined):
            if _plain(line) not in plain_wanted and not _said_unquoted(line, original):
                joined = re.sub(
                    rf"[\s,]*(?:and\s+)?(?:{_SPEECH_VERB}\s*)?[\"“]{re.escape(line)}[\"”]", "", joined, count=1
                )
    got = _quotes(joined)
    if got != wanted:
        if wanted and len(got) == len(wanted):
            joined = _restore_quotes(joined, wanted)
        elif wanted or not all(_said_unquoted(line, original) for line in got):
            return None
    # A shot left with only a label after its invented line went is dropped.
    texts = [text.strip().rstrip(" ,") for text in joined.split(" | ")]
    keep = [index for index, text in enumerate(texts) if re.sub(r"Image\s+\d+", "", text).strip(" ,.")]
    if len(keep) < 2:
        return None
    texts = [texts[index] for index in keep]
    framings = [shots[index][0] for index in keep]
    return _assemble(texts, _even_tags(len(texts), seconds), framings, descriptions)


_WEARS = re.compile(
    r"\bImage\s*(\d+)\s*,?\s*(?:is\s+)?(?:wearing|wears|dressed in|puts on)\s+Image\s*(\d+)(?!\d)", re.IGNORECASE
)


def keep_wearing(original: str, script: str) -> str:
    """``script`` with each "Image A wearing Image B" of ``original`` that the rewrite dropped put
    back at the first mention of Image A outside a quote. The run dresses the wearer only when
    the script says so."""
    for wearer, garment in dict.fromkeys(_WEARS.findall(original)):
        if any(pair == (wearer, garment) for pair in _WEARS.findall(script)):
            continue
        pieces = re.split(r'("[^"]*"|“[^”]*”)', script)
        mention = re.compile(rf"\bImage {wearer}(?!\d)")
        for index, piece in enumerate(pieces):
            if not piece.startswith(('"', "“")) and mention.search(piece):
                pieces[index] = mention.sub(f"Image {wearer} wearing Image {garment}", piece, count=1)
                break
        script = "".join(pieces)
    return script
