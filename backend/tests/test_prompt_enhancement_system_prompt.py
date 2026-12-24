"""Unit tests for the pure prompt-enhancement helpers (no GPU, no Fake service needed)."""

from __future__ import annotations

import pytest
from api_types import (
    DownloadSpec,
    DownloadVariant,
    IcLoraCatalogItem,
    InputSpec,
    InstructionSection,
    LoraCatalogItem,
    PromptTemplatePlaceholder,
    PromptTemplateSpec,
)
from services.prompt_enhancement import (
    build_audio_visual_caption_system_prompt,
    build_conditioning_system_prompt,
    build_i2v_user_prompt_text,
    build_ic_lora_enhancement_system_prompt,
    build_keyframe_enhancement_system_prompt,
    build_lora_enhancement_system_prompt,
    build_template_fill_system_prompt,
    enforce_trigger_placement,
    enforce_trigger_placements,
    fill_prompt_template,
    parse_template_fill_response,
    render_catalog_item_block,
    resolve_i2v_frames,
)
from services.prompt_enhancement.i2v_frames import strip_panel_labels


def _dl(filename: str = "x.safetensors") -> DownloadSpec:
    return DownloadSpec(
        repo_id="org/x",
        variants=[DownloadVariant(id="default", label="Default", filename=filename, size_bytes=10, base_model="LTX-2.3")],
    )


def _lora(**overrides: object) -> LoraCatalogItem:
    defaults: dict[str, object] = dict(
        id="test-lora",
        name="Test Lora",
        description="d",
        download=_dl(),
        requires_hf_login=False,
    )
    defaults.update(overrides)
    return LoraCatalogItem(**defaults)


def _ic_lora(**overrides: object) -> IcLoraCatalogItem:
    defaults: dict[str, object] = dict(
        id="test-ic-lora",
        name="Test IC-LoRA",
        description="d",
        download=_dl(),
        requires_hf_login=False,
        input=InputSpec(kind="video"),
    )
    defaults.update(overrides)
    return IcLoraCatalogItem(**defaults)


# ============================================================
# render_catalog_item_block
# ============================================================


def test_block_includes_summary_and_prompting_excludes_tips_and_input():
    lora = _lora(
        instructions=[
            InstructionSection(kind="summary", title="What it does", body="Does the thing."),
            InstructionSection(kind="prompting", title="Prompt", body=["Say the thing.", "Example: the thing."]),
            InstructionSection(kind="tips", title="Tips", body="Strength 1.0."),
            InstructionSection(kind="input", title="Input", body="An image."),
        ]
    )
    block = render_catalog_item_block(lora)
    assert "Does the thing." in block
    assert "Say the thing." in block
    # The example goes with the other examples, under the label that says not to copy its subject.
    assert block.index("Example prompts") < block.index("- the thing.")
    assert "Strength 1.0." not in block
    assert "An image." not in block


def test_block_lists_a_prompting_example_line_as_an_example_not_an_instruction():
    lora = _lora(instructions=[InstructionSection(kind="prompting", title="Prompt", body="Example: a fox")])
    block = render_catalog_item_block(lora)
    assert "Example:" not in block
    assert block.index("Example prompts") < block.index("- a fox")


def test_block_includes_trigger_instruction_first_token():
    lora = _lora(trigger="TRIG", trigger_placement="first_token")
    block = render_catalog_item_block(lora)
    assert '"TRIG"' in block
    assert "first word" in block


def test_block_includes_trigger_instruction_anywhere():
    lora = _lora(trigger="TRIG", trigger_placement="anywhere")
    block = render_catalog_item_block(lora)
    assert '"TRIG"' in block
    assert "somewhere" in block


def test_block_omits_trigger_instruction_when_no_trigger():
    lora = _lora()
    block = render_catalog_item_block(lora)
    assert "Trigger word" not in block


def test_block_includes_enhancement_examples():
    lora = _lora(enhancement_examples=["ex one", "ex two"])
    block = render_catalog_item_block(lora)
    assert "ex one" in block
    assert "ex two" in block


def test_examples_are_framed_as_style_targets_not_text_to_copy():
    block = render_catalog_item_block(_lora(enhancement_examples=["ex one"]))
    assert "Match their style and level of detail" in block
    assert "Do not copy their wording" in block
    assert block.index("Do not copy their wording") < block.index("ex one")


def test_block_has_no_examples_section_when_none_given():
    lora = _lora()
    assert "Example prompts" not in render_catalog_item_block(lora)


# ============================================================
# build_lora_enhancement_system_prompt / build_ic_lora_enhancement_system_prompt
# ============================================================


def test_multi_lora_prompt_includes_every_lora_in_order():
    a = _lora(id="a", name="Alpha", trigger="ALPHA", trigger_placement="first_token")
    b = _lora(id="b", name="Beta", trigger="BETA", trigger_placement="anywhere")
    prompt = build_lora_enhancement_system_prompt([a, b])
    assert prompt.index("Alpha") < prompt.index("Beta")
    assert "ALPHA" in prompt and "BETA" in prompt
    assert "every listed trigger" in prompt


def test_lora_prompt_forbids_prefaces_and_markdown():
    a = _lora(id="a", name="Alpha")
    prompt = build_lora_enhancement_system_prompt([a])
    assert "No titles, headings, prefaces" in prompt
    assert "markdown" in prompt.lower()


def test_ic_lora_prompt_includes_the_item():
    ic = _ic_lora(name="Colorizer", trigger="COLORIZE", trigger_placement="anywhere")
    prompt = build_ic_lora_enhancement_system_prompt(ic)
    assert "Colorizer" in prompt
    assert "COLORIZE" in prompt


def test_ic_lora_prompt_forbids_prefaces_and_markdown():
    ic = _ic_lora(name="Colorizer")
    prompt = build_ic_lora_enhancement_system_prompt(ic)
    assert "No titles, headings, prefaces" in prompt
    assert "markdown" in prompt.lower()


# ============================================================
# fill_prompt_template
# ============================================================


def test_fill_prompt_template_substitutes_free_text_placeholders():
    spec = PromptTemplateSpec(
        template="Reference shows {reference}. COLORIZE {result}.",
        placeholders={"reference": PromptTemplatePlaceholder(), "result": PromptTemplatePlaceholder()},
    )
    result = fill_prompt_template(spec, {"reference": "a grey rabbit", "result": "a brown rabbit"})
    assert result == "Reference shows a grey rabbit. COLORIZE a brown rabbit."


def test_fill_prompt_template_does_not_double_the_period_after_a_value_that_ends_with_one():
    spec = PromptTemplateSpec(
        template="Reference sheet: {panels}. Generated video: {action}.",
        placeholders={"panels": PromptTemplatePlaceholder(), "action": PromptTemplatePlaceholder()},
    )
    result = fill_prompt_template(spec, {"panels": "a dog; a ball.", "action": "the dog runs.."})
    assert result == "Reference sheet: a dog; a ball. Generated video: the dog runs."


def test_template_fill_system_prompt_shows_the_template():
    template = "Reference shows {reference}. ADD WATER {result}."
    item = _lora(
        prompt_template=PromptTemplateSpec(
            template=template,
            placeholders={"reference": PromptTemplatePlaceholder(), "result": PromptTemplatePlaceholder()},
        )
    )
    assert template in build_template_fill_system_prompt(item)


def test_fill_prompt_template_degenerate_no_placeholders():
    spec = PromptTemplateSpec(template="upscale", placeholders={})
    assert fill_prompt_template(spec, {}) == "upscale"


def test_fill_prompt_template_rejects_missing_value():
    spec = PromptTemplateSpec(template="{a}", placeholders={"a": PromptTemplatePlaceholder()})
    with pytest.raises(ValueError):
        fill_prompt_template(spec, {})


def test_fill_prompt_template_rejects_extra_value():
    spec = PromptTemplateSpec(template="{a}", placeholders={"a": PromptTemplatePlaceholder()})
    with pytest.raises(ValueError):
        fill_prompt_template(spec, {"a": "x", "b": "y"})


def test_fill_prompt_template_enforces_enum_choices():
    spec = PromptTemplateSpec(
        template="crossview. new camera angle: {azimuth}.",
        placeholders={"azimuth": PromptTemplatePlaceholder(choices=["lower", "higher"])},
    )
    assert fill_prompt_template(spec, {"azimuth": "lower"}) == "crossview. new camera angle: lower."
    with pytest.raises(ValueError):
        fill_prompt_template(spec, {"azimuth": "sideways"})


# ============================================================
# enforce_trigger_placement
# ============================================================


def test_enforce_first_token_noop_when_already_leading():
    assert enforce_trigger_placement("TRIG do a thing", "TRIG", "first_token") == "TRIG do a thing"


def test_enforce_first_token_prepends_when_missing():
    assert enforce_trigger_placement("do a thing", "TRIG", "first_token") == "TRIG do a thing"


def test_enforce_first_token_prepends_when_present_but_not_leading():
    assert enforce_trigger_placement("do a TRIG thing", "TRIG", "first_token") == "TRIG do a TRIG thing"


def test_enforce_anywhere_noop_when_present():
    assert enforce_trigger_placement("do a TRIG thing", "TRIG", "anywhere") == "do a TRIG thing"


def test_enforce_anywhere_appends_when_missing():
    assert enforce_trigger_placement("do a thing", "TRIG", "anywhere") == "do a thing TRIG"


def test_enforce_trigger_placement_case_insensitive_match():
    assert enforce_trigger_placement("trig do a thing", "TRIG", "first_token") == "trig do a thing"


def test_enforce_trigger_placement_strips_trailing_punctuation_for_match():
    # trigger "crtanim," already present (sans the literal trailing comma) at the front.
    assert enforce_trigger_placement("crtanim a scene", "crtanim,", "first_token") == "crtanim a scene"


def test_enforce_trigger_placement_does_not_match_as_substring_of_a_longer_trigger():
    # Regression: a real catalog pair — "f4nt4sy" is a prefix of "f4nt4sy4n1m6". A plain
    # substring/startswith check would treat "f4nt4sy" as already present whenever only the
    # longer trigger is, silently skipping its own enforcement.
    text = "a f4nt4sy4n1m6 scene"
    assert enforce_trigger_placement(text, "f4nt4sy", "anywhere") == f"{text} f4nt4sy"
    assert enforce_trigger_placement(text, "f4nt4sy", "first_token") == f"f4nt4sy {text}"


# ============================================================
# enforce_trigger_placements (plural, multi-item composition)
# ============================================================


def test_enforce_placements_applies_every_item_with_a_trigger():
    a = _lora(trigger="ALPHA", trigger_placement="anywhere")
    b = _lora(trigger="BETA", trigger_placement="anywhere")
    result = enforce_trigger_placements("do a thing", [a, b])
    assert "ALPHA" in result and "BETA" in result


def test_enforce_placements_skips_items_without_a_trigger():
    a = _lora()
    result = enforce_trigger_placements("do a thing", [a])
    assert result == "do a thing"


def test_enforce_placements_only_one_first_token_leader():
    a = _lora(trigger="ALPHA", trigger_placement="first_token")
    b = _lora(trigger="BETA", trigger_placement="first_token")
    result = enforce_trigger_placements("do a thing", [a, b])
    # ALPHA claims the lead; BETA is downgraded to anywhere instead of clobbering it.
    assert result.startswith("ALPHA")
    assert "BETA" in result
    assert not result.startswith("BETA")


# ============================================================
# build_template_fill_system_prompt / parse_template_fill_response
# ============================================================


def test_template_fill_prompt_lists_placeholder_keys_and_choices():
    ic = _ic_lora(
        prompt_template=PromptTemplateSpec(
            template="crossview. new camera angle: {azimuth}.",
            placeholders={"azimuth": PromptTemplatePlaceholder(choices=["lower", "higher"])},
        )
    )
    prompt = build_template_fill_system_prompt(ic)
    assert '"azimuth"' in prompt
    assert "lower" in prompt and "higher" in prompt
    assert "JSON" in prompt


def test_template_fill_prompt_includes_item_block():
    ic = _ic_lora(
        name="Colorizer",
        prompt_template=PromptTemplateSpec(
            template="{reference} {result}",
            placeholders={"reference": PromptTemplatePlaceholder(), "result": PromptTemplatePlaceholder()},
        ),
    )
    assert "Colorizer" in build_template_fill_system_prompt(ic)


def test_parse_template_fill_response_plain_json():
    values = parse_template_fill_response('{"reference": "a rabbit", "result": "a brown rabbit"}', {"reference", "result"})
    assert values == {"reference": "a rabbit", "result": "a brown rabbit"}


def test_parse_template_fill_response_strips_markdown_fence():
    raw = '```json\n{"a": "x"}\n```'
    assert parse_template_fill_response(raw, {"a"}) == {"a": "x"}


def test_parse_template_fill_response_extracts_fence_after_leading_garbage():
    # Observed in the wild: the model prepends a dangling fragment before the fenced JSON.
    raw = (
        ', but the rabbit is now standing in a shallow pool of water reflecting the sky.\n'
        '```json\n{\n  "reference": "Rabbit on mossy rocks, dry scene",\n'
        '  "result": "Rabbit in shallow pool, sky reflection"\n}\n```'
    )
    values = parse_template_fill_response(raw, {"reference", "result"})
    assert values == {
        "reference": "Rabbit on mossy rocks, dry scene",
        "result": "Rabbit in shallow pool, sky reflection",
    }


def test_parse_template_fill_response_extracts_unfenced_json_from_prose():
    raw = 'Sure, here you go: {"a": "x"} — hope that helps!'
    assert parse_template_fill_response(raw, {"a"}) == {"a": "x"}


def test_parse_template_fill_response_rejects_invalid_json():
    with pytest.raises(ValueError):
        parse_template_fill_response("not json", {"a"})


def test_parse_template_fill_response_rejects_wrong_keys():
    with pytest.raises(ValueError):
        parse_template_fill_response('{"a": "x"}', {"b"})


def test_parse_template_fill_response_rejects_non_string_value():
    with pytest.raises(ValueError):
        parse_template_fill_response('{"a": 5}', {"a"})


# ============================================================
# build_conditioning_system_prompt (built-in canny/depth, no catalog entry)
# ============================================================


def test_depth_conditioning_prompt_forbids_reinventing_the_scene():
    prompt = build_conditioning_system_prompt("depth")
    assert "depth" in prompt.lower()
    assert "faithfully" in prompt.lower()
    assert "don't invent" in prompt.lower()


def test_canny_conditioning_prompt_forbids_reinventing_the_scene():
    prompt = build_conditioning_system_prompt("canny")
    assert "edge" in prompt.lower()
    assert "faithfully" in prompt.lower()


def test_conditioning_prompts_forbid_prefaces_and_markdown():
    for conditioning_type in ("canny", "depth"):
        prompt = build_conditioning_system_prompt(conditioning_type)
        assert "No titles, headings, prefaces" in prompt


def test_i2v_user_text_keeps_first_only_wording():
    assert build_i2v_user_prompt_text("a cat", has_last=False) == "User Raw Input Prompt: a cat."


def test_i2v_user_text_empty_prompt_captions_from_frames():
    assert "No user prompt" in build_i2v_user_prompt_text("", has_last=False)
    assert "first frame to the last" in build_i2v_user_prompt_text("  ", has_last=True)


def test_i2v_user_text_empty_prompt_interpolates_keyframes():
    text = build_i2v_user_prompt_text("", has_last=False, keyframe_count=3)
    assert "No extra user instructions" in text
    assert "keyframes in order" in text


def test_i2v_user_text_keyframes_treat_typed_prompt_as_extra_instructions():
    assert (
        build_i2v_user_prompt_text("walk slowly", has_last=False, keyframe_count=2)
        == "Extra user instructions: walk slowly"
    )


def test_i2v_user_text_keyframes_include_clip_duration_and_fps():
    text = build_i2v_user_prompt_text(
        "walk slowly",
        has_last=False,
        keyframe_count=2,
        duration=5,
        fps=24,
    )
    assert text.startswith("Clip: 5 seconds at 24 fps.")
    assert "Extra user instructions: walk slowly" in text


def test_i2v_user_text_keyframes_empty_prompt_still_includes_clip():
    text = build_i2v_user_prompt_text(
        "",
        has_last=False,
        keyframe_count=3,
        duration=5,
        fps=24,
    )
    assert text.startswith("Clip: 5 seconds at 24 fps.")
    assert "No extra user instructions" in text


def test_i2v_user_text_omits_clip_line_for_non_positive_timing():
    text = build_i2v_user_prompt_text(
        "walk slowly",
        has_last=False,
        keyframe_count=2,
        duration=0,
        fps=0,
    )
    assert "Clip:" not in text
    assert text == "Extra user instructions: walk slowly"


def test_i2v_user_text_omits_clip_line_unless_duration_and_fps_are_both_positive():
    seconds_only = build_i2v_user_prompt_text(
        "walk slowly",
        has_last=False,
        keyframe_count=2,
        duration=5,
        fps=0,
    )
    fps_only = build_i2v_user_prompt_text(
        "walk slowly",
        has_last=False,
        keyframe_count=2,
        duration=-1,
        fps=24,
    )
    assert "Clip:" not in seconds_only
    assert "Clip:" not in fps_only


def test_keyframe_system_prompt_treats_stills_as_ground_truth():
    prompt = build_keyframe_enhancement_system_prompt()
    assert "visual ground truth" in prompt
    assert "strength (0 to 1)" in prompt
    assert "full lock" in prompt.lower()
    assert "extra user instructions" in prompt.lower()
    assert "ONE person who moved" in prompt
    assert "never teleport" in prompt
    assert "ONLY the rewritten prompt" in prompt
    assert "soundscape" not in prompt.lower()
    assert "REFERENCE IMAGE" not in prompt
    lowered = prompt.lower()
    assert "blend" in lowered or "compromise" in lowered
    assert "wardrobe" in lowered or "clothing" in lowered
    assert "at the start" in lowered
    assert "by two seconds" in lowered
    assert "at the end" in lowered


def test_keyframe_system_prompt_keeps_native_caption_style_when_audio_visual():
    prompt = build_keyframe_enhancement_system_prompt(audio_visual=True)
    native = build_audio_visual_caption_system_prompt(t2v=False)
    assert prompt.startswith(native)
    assert "visual ground truth" in prompt
    assert "at the start" in prompt.lower()
    assert "ONLY the rewritten prompt" in prompt


def test_resolve_i2v_frames_single_image_is_unlabeled():
    assert resolve_i2v_frames("/opening.png") == [("/opening.png", None)]


def test_resolve_i2v_frames_first_and_last_keep_legacy_labels():
    assert resolve_i2v_frames("/opening.png", "/closing.png") == [
        ("/opening.png", "First frame:"),
        ("/closing.png", "Last frame:"),
    ]


def test_resolve_i2v_frames_numbers_middle_markers():
    assert resolve_i2v_frames(
        "/unused.png",
        keyframes=[("/closing.png", 80, 1.0), ("/opening.png", 0, 1.0), ("/middle.png", 40, 0.7)],
    ) == [
        ("/opening.png", "Keyframe 1: frame 0, strength 1."),
        ("/middle.png", "Keyframe 2: frame 40, strength 0.7."),
        ("/closing.png", "Keyframe 3: frame 80, strength 1."),
    ]


def test_resolve_i2v_frames_includes_clock_time_when_fps_is_known():
    assert resolve_i2v_frames(
        "/unused.png",
        keyframes=[("/opening.png", 0, 1.0), ("/middle.png", 40, 0.7)],
        fps=24,
    ) == [
        ("/opening.png", "Keyframe 1: frame 0 (0.00s), strength 1."),
        ("/middle.png", "Keyframe 2: frame 40 (1.67s), strength 0.7."),
    ]


def test_resolve_i2v_frames_single_keyframe_is_unlabeled_without_fps():
    assert resolve_i2v_frames("/unused.png", keyframes=[("/opening.png", 0, 1.0)]) == [
        ("/opening.png", None),
    ]


def test_resolve_i2v_frames_single_keyframe_includes_clock_when_fps_is_known():
    assert resolve_i2v_frames(
        "/unused.png",
        keyframes=[("/opening.png", 0, 1.0)],
        fps=24,
    ) == [
        ("/opening.png", "Keyframe 1: frame 0 (0.00s), strength 1."),
    ]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ('{"panels": "Panel 1 of a golden dog; Panel 2 of a red ball"}', '{"panels": "a golden dog; a red ball"}'),
        ('{"panels": "Panel 1 of 2: a golden dog; Panel 2 of 2: a red ball"}', '{"panels": "a golden dog; a red ball"}'),
    ],
)
def test_strip_panel_labels_removes_labels_the_rewriter_copied_into_its_reply(reply: str, expected: str):
    assert strip_panel_labels(reply) == expected
