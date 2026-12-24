"""The Multiple Subject Reference script Enhance: framing per shot or full shots, and the route."""

from __future__ import annotations

import pytest


_SCRIPT = (
    'Wide shot of the beach. Image 1 stands on the left. Image 2 on the right. | '
    'Close-up of Image 1. Audio 1 (Image 1): "This beach will be your grave!" | '
    'Close-up of Image 2. Audio 2 (Image 2): "We\'ll see about that!"'
)


def test_a_script_with_shots_is_framed_in_one_call_and_keeps_the_users_words(
    client, fake_services, create_fake_model_files
) -> None:
    create_fake_model_files(include_prompt_enhancer=True)
    fake_services.prompt_enhancer_pipeline.enhanced_prompt = (
        "1. wide shot matching Image 3 2. close-up of Image 1 3. close-up of Image 2"
    )
    script = 'Image 1 waves at Image 2 | Image 1 says "Hi." | she laughs'
    response = client.post(
        "/api/msr/enhance-script",
        json={"descriptions": "Image 1: A kangaroo.\nImage 2: A fox.\nImage 3: Scene, a beach.", "script": script,
              "provider": "local", "seconds": 9},
    )

    assert response.status_code == 200, response.text
    assert response.json()["script"] == (
        '[3s] The camera axis stays fixed, wide shot matching Image 3, Image 1 waves at Image 2 | '
        '[3s] The camera cuts to a close-up of Image 1, Image 1 says "Hi." | '
        "[3s] The camera cuts to a close-up of Image 2, she laughs"
    )
    calls = fake_services.prompt_enhancer_pipeline.enhance_t2v_calls
    assert len(calls) == 1
    assert "1. Image 1 waves at Image 2" in calls[0]["prompt"] and "Image 1: A kangaroo" in calls[0]["prompt"]
    assert "name its action in at most five words" in calls[0]["system_prompt"]
    assert calls[0]["block_repeats"] is False


def test_the_route_never_fails_for_what_the_model_wrote(
    client, fake_services, create_fake_model_files
) -> None:
    # A reply with no usable framing still returns every shot and line, with plain framings.
    create_fake_model_files(include_prompt_enhancer=True)
    fake_services.prompt_enhancer_pipeline.enhanced_prompt = 'Image 1 says "something else" | nonsense'
    response = client.post("/api/msr/enhance-script", json={"script": _SCRIPT, "provider": "local", "seconds": 9})
    assert response.status_code == 200, response.text
    script = response.json()["script"]
    assert '"This beach will be your grave!"' in script and '"We\'ll see about that!"' in script
    assert "something else" not in script and script.count("|") == 2
    pipeline = fake_services.prompt_enhancer_pipeline
    assert len(pipeline.enhance_t2v_calls) == 1 and pipeline.loaded_blocks == 1


def test_the_roster_keeps_the_first_words_without_the_role_word() -> None:
    # Bug caught: the roster kept "Image 2: Character, cat" and Gemma wrote "Character cat says".
    from services.prompt_enhancement.msr_script import msr_roster

    descriptions = (
        "Image 1: Kangaroo, cartoonish 3D kangaroo warrior, muscular build, tan fur, long legs.\n"
        "Image 2: Character, cat, young and chubby build, orange fur.\n"
        "A note the user typed.\n"
        "Image 3: Object, the kangaroo\'s katana sword, a long curved blade, a gold guard.\n"
        "Image 4: Scene, sandy beach, foreground wet sand, background cliffs.\n"
        "Audio 1: Male voice, belongs only to Image 1."
    )
    assert msr_roster(descriptions).splitlines() == [
        "Image 1: Kangaroo, cartoonish 3D kangaroo warrior",
        "Image 2: cat, young and chubby build",
        "Image 3: a thing, the kangaroo\'s katana sword, a long curved blade",
        "Image 4: the place, sandy beach, foreground wet sand",
        "Audio 1: Male voice, belongs only to Image 1.",
    ]


def test_the_clip_length_reaches_the_rewrite(client, fake_services, create_fake_model_files) -> None:
    create_fake_model_files(include_prompt_enhancer=True)
    fake_services.prompt_enhancer_pipeline.enhanced_prompt = "[5s] Wide shot of Image 1. | [5s] The camera cuts to Image 2."
    response = client.post(
        "/api/msr/enhance-script", json={"script": "A wide view, then a close one.", "provider": "local", "seconds": 10}
    )
    assert response.status_code == 200, response.text
    assert "Clip length: 10 seconds." in fake_services.prompt_enhancer_pipeline.enhance_t2v_calls[0]["prompt"]


def test_speaker_names_skip_the_character_role_word() -> None:
    from services.prompt_enhancement.msr_script import _speaker_names

    descriptions = (
        "Image 1: Character, anthropomorphic cat, small and chubby build.\n"
        "Image 2: Character, octopus, smooth purple body.\n"
        "Image 3: Object, ceramic tea set.\n"
        "Image 4: Scene, open ocean."
    )
    assert _speaker_names(descriptions) == {1: {"cat"}, 2: {"octopus"}}


def test_a_framing_reply_is_parsed_per_shot_and_bad_lines_get_a_default() -> None:
    from services.prompt_enhancement.msr_script import assemble_framed_script, framings_by_shot, parse_shot_lines

    descriptions = "Image 1: Character, girl.\nImage 2: Character, dog.\nImage 3: Scene, park."
    reply = '1. wide shot matching Image 3, Image 1 is on the left 2. Image 2 runs "Go!" 3. close-up of Image 7'
    framings = framings_by_shot(parse_shot_lines(reply, descriptions), 3)
    assert framings == ["wide shot matching Image 3, Image 1 is on the left", None, None]
    script = assemble_framed_script(
        'the girl throws a ball | the dog catches it | close-up of the girl, she says "Good boy."',
        framings, 9, descriptions,
    )
    assert script == (
        "[3s] The camera axis stays fixed, wide shot matching Image 3, Image 1 is on the left, Image 1 throws a ball | "
        "[3s] The camera cuts to a medium shot, Image 2 catches it | "
        '[3s] The camera cuts to a close-up of Image 1, she says "Good boy."'
    )


def test_a_shot_that_names_a_word_like_shot_is_not_taken_for_a_framing() -> None:
    from services.prompt_enhancement.msr_script import assemble_framed_script

    script = assemble_framed_script("Image 1 waits | Image 1 takes a shot at the goal", [None, "close-up of Image 1"])
    assert script.endswith("The camera cuts to a close-up of Image 1, Image 1 takes a shot at the goal")


_PARK = "Image 1: Character, girl.\nImage 2: Character, dog.\nImage 3: Scene, park."


def test_a_split_idea_never_gets_a_shot_shorter_than_3_seconds() -> None:
    from services.prompt_enhancement.msr_script import assemble_full_shots, msr_full_shots_request, parse_full_shots

    idea = "the girl throws a ball and the dog catches it"
    assert "Write 2 to 2 shots" in msr_full_shots_request(idea, _PARK, 8)
    reply = "Shot 1: Image 1 throws a ball. Shot 2: Image 2 runs. Shot 3: Image 2 catches it."
    # Three shots in 8 s would be 2.5 s each; the reply is refused instead.
    assert assemble_full_shots(idea, parse_full_shots(reply), 8, _PARK) is None


def test_the_route_writes_a_one_line_idea_as_full_shots_in_one_call(
    client, fake_services, create_fake_model_files
) -> None:
    create_fake_model_files(include_prompt_enhancer=True)
    pipeline = fake_services.prompt_enhancer_pipeline
    pipeline.enhanced_prompt = (
        "Shot 1: Wide shot matching Image 3. Image 1 throws a ball. "
        "Shot 2: The camera cuts to a close-up of Image 2. Image 2 catches it."
    )
    response = client.post(
        "/api/msr/enhance-script",
        json={"descriptions": _PARK, "script": "the girl throws a ball and the dog catches it",
              "provider": "local", "seconds": 8},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "script": "[4s] Wide shot matching Image 3. Image 1 throws a ball | "
        "[4s] The camera cuts to a close-up of Image 2. Image 2 catches it",
        "note": None,
    }
    assert len(pipeline.enhance_t2v_calls) == 1
    assert "Idea: the girl throws a ball" in pipeline.enhance_t2v_calls[0]["prompt"]
    assert pipeline.enhance_t2v_calls[0]["reply_start"] == "Shot 1:"


def test_an_unusable_reply_keeps_the_idea_as_one_framed_shot_with_a_note(
    client, fake_services, create_fake_model_files
) -> None:
    create_fake_model_files(include_prompt_enhancer=True)
    # No "Shot 1:" marks: the full shots are refused. The idea stays one shot, its names labelled.
    pipeline = fake_services.prompt_enhancer_pipeline
    pipeline.enhanced_prompt = '1. wide shot | Image 1 throws a ball 2. close-up of Image 1 | Image 1 says "Fetch!"'
    response = client.post(
        "/api/msr/enhance-script",
        json={"descriptions": _PARK, "script": "the girl throws a ball and the dog catches it",
              "provider": "local", "seconds": 8},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "script": "[8s] The camera axis stays fixed, wide shot matching Image 3, Image 1 throws a ball and Image 2 catches it",
        "note": "The idea was kept as one shot. Split it with ' | ' to choose the shots yourself.",
    }
    assert len(pipeline.enhance_t2v_calls) == 1


def test_a_short_clip_writes_the_idea_as_one_full_shot_without_a_note(
    client, fake_services, create_fake_model_files
) -> None:
    create_fake_model_files(include_prompt_enhancer=True)
    # Bug caught: a 4 s clip asked for "at most 1 shots" and came back with the "split it" note.
    pipeline = fake_services.prompt_enhancer_pipeline
    pipeline.enhanced_prompt = "Shot 1: Wide shot matching Image 3. Image 1 throws a ball and Image 2 catches it."
    response = client.post(
        "/api/msr/enhance-script",
        json={"descriptions": _PARK, "script": "the girl throws a ball and the dog catches it",
              "provider": "local", "seconds": 4},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "script": "Wide shot matching Image 3. Image 1 throws a ball and Image 2 catches it",
        "note": None,
    }
    assert "Write 1 shot." in pipeline.enhance_t2v_calls[0]["prompt"]


def test_even_shot_lengths_add_up_to_the_clip() -> None:
    # Bug caught: 10 s over 3 shots gave three 3.5 s shots, 10.5 s for a 10 s clip.
    from inference.msr.prompt_relay import segment_seconds
    from services.prompt_enhancement.msr_script import assemble_framed_script

    script = assemble_framed_script("Image 1 waves | Image 2 nods | Image 1 laughs", [None, None, None], 10)
    assert segment_seconds(script) == [3.0, 3.0, 4.0]


def test_the_roster_marks_a_subject_the_user_made_an_object_as_a_thing() -> None:
    # Bug caught: Enhance saw a cape as a cast member, placed it "on the right" and the video
    # drew the cape on its own mannequin beside the bear.
    from services.prompt_enhancement.msr_script import msr_roster

    roster = msr_roster("Image 1: bear, brown fur\nImage 2: red cape, gold trim\nImage 3: Scene, bamboo forest", ["character", "object"])

    assert roster.splitlines() == ["Image 1: bear, brown fur", "Image 2: a thing, red cape, gold trim", "Image 3: the place, bamboo forest"]


def test_a_wearing_the_rewrite_dropped_is_put_back_at_the_wearers_first_mention() -> None:
    # Bug caught: Enhance wrote "Image 1 strikes a hero pose" for "Image 1 wearing Image 2 strikes
    # a hero pose", so the run never dressed the bear and the cape stood apart.
    from services.prompt_enhancement.msr_script import keep_wearing

    script = keep_wearing(
        'Image 1 wearing Image 2 strikes a hero pose, the frog says "Image 1 rocks!"',
        'The camera axis stays fixed, wide shot, Image 1 strikes a hero pose | Image 3 says "Image 1 rocks!"',
    )

    assert script == (
        'The camera axis stays fixed, wide shot, Image 1 wearing Image 2 strikes a hero pose | Image 3 says "Image 1 rocks!"'
    )


_FETCH = 'the girl throws a ball, the dog catches it and she says "Good boy."'


def test_full_shots_drop_a_line_the_idea_does_not_have_and_a_repeated_one() -> None:
    # Bug caught: Gemma gave the dog a "Woof!" line and said "Good boy." twice; the run spoke both.
    from services.prompt_enhancement.msr_script import assemble_full_shots, parse_full_shots

    reply = (
        'Shot 1: Wide shot matching Image 3. Image 1 throws a ball. Image 2 says "Woof!" '
        "Shot 2: The camera cuts to a close-up of Image 2. Image 2 catches it. "
        "Shot 3: The camera cuts to a close-up of Image 1. Image 2 speaks while Image 1 listens silently "
        'with lips closed. Image 2 says "Fetch!" Image 1 says "Good boy." Image 1 says "Good boy."'
    )
    assert assemble_full_shots(_FETCH, parse_full_shots(reply), 9, _PARK) == (
        "[3s] Wide shot matching Image 3. Image 1 throws a ball | "
        "[3s] The camera cuts to a close-up of Image 2. Image 2 catches it | "
        '[3s] The camera cuts to a close-up of Image 1. Image 1 says "Good boy."'
    )


def test_full_shots_missing_a_line_of_the_idea_are_refused() -> None:
    from services.prompt_enhancement.msr_script import assemble_full_shots, parse_full_shots

    reply = "Shot 1: Wide shot matching Image 3. Image 1 throws a ball. Shot 2: Close-up of Image 2. Image 2 catches it."
    assert assemble_full_shots(_FETCH, parse_full_shots(reply), 9, _PARK) is None


def test_a_later_shot_that_swaps_the_sides_is_put_back_on_shot_1s_sides() -> None:
    # Bug caught: a side shot put "Image 2 on the left and Image 1 on the right" and the pair
    # jumped across the cut.
    from services.prompt_enhancement.msr_script import assemble_full_shots, parse_full_shots

    reply = (
        "Shot 1: Image 1 is established on the left side of the frame and Image 2 on the right side. "
        "Image 1 throws a ball. Shot 2: The camera cuts to a side medium two-person shot with Image 2 "
        "on the left and Image 1 on the right. Image 2 catches it."
    )
    script = assemble_full_shots("the girl throws a ball and the dog catches it", parse_full_shots(reply), 8, _PARK)
    assert script is not None
    assert "with Image 1 on the left and Image 2 on the right. Image 2 catches it" in script


def test_a_line_with_a_voice_clip_is_written_as_the_clip_of_its_speaker() -> None:
    from services.prompt_enhancement.msr_script import assemble_full_shots, parse_full_shots

    voiced = _PARK + "\nAudio 1: Female voice, belongs only to Image 1."
    reply = 'Shot 1: Wide shot matching Image 3. Image 1 throws a ball and Image 2 catches it. Image 1 says "Good boy."'
    assert assemble_full_shots(_FETCH, parse_full_shots(reply), 4, voiced) == (
        'Wide shot matching Image 3. Image 1 throws a ball and Image 2 catches it. Audio 1 (Image 1): "Good boy."'
    )


def test_an_image_number_ending_a_shot_list_line_is_not_read_as_the_next_shot() -> None:
    # Bug caught: "gives the ball to Image 3. 2. close-up" lost the 3 and the action ended "to Image".
    from services.prompt_enhancement.msr_script import parse_shot_lines

    descriptions = "Image 1: girl.\nImage 2: dog.\nImage 3: ball.\nImage 4: Scene, park."
    reply = "1. wide shot | Image 1 gives the ball to Image 3. 2. close-up of Image 2 | Image 2 barks"
    assert parse_shot_lines(reply, descriptions) == [
        (1, "wide shot", "Image 1 gives the ball to Image 3"),
        (2, "close-up of Image 2", "Image 2 barks"),
    ]


def test_a_two_word_name_becomes_its_image_without_a_leftover_word() -> None:
    # Bug caught: "the coffee cup" became "Image 2 cup".
    from services.prompt_enhancement.msr_script import _name_speakers

    descriptions = "Image 1: girl, red coat.\nImage 2: coffee cup, white ceramic.\nImage 3: Scene, cafe."
    assert _name_speakers("Image 1 lifts the coffee cup and smiles", descriptions) == "Image 1 lifts Image 2 and smiles"


def test_a_line_said_by_a_name_counts_as_that_characters_line() -> None:
    # Bug caught: local Gemma wrote 'The parrot says "Watch this!"'; the line was looked for before
    # names became image numbers, so it counted as missing and every reply for the idea was refused.
    from services.prompt_enhancement.msr_script import assemble_full_shots, parse_full_shots

    descriptions = "Image 1: cat, ginger fur.\nImage 2: parrot, green feathers.\nImage 3: Scene, skate park."
    reply = 'Shot 1: Image 1 and Image 2 ride down the ramp. The parrot says "Watch this!"'
    assert assemble_full_shots('the parrot says "Watch this!"', parse_full_shots(reply), 4, descriptions) == (
        'Image 1 and Image 2 ride down the ramp. Image 2 says "Watch this!"'
    )


def test_full_shots_naming_an_image_the_list_does_not_have_are_refused() -> None:
    # Bug caught: Gemini wrote "Insert close-up of Image 4" for a prop with no image of its own.
    from services.prompt_enhancement.msr_script import assemble_full_shots, parse_full_shots

    reply = "Shot 1: Image 1 throws a ball. Shot 2: Insert close-up of Image 4, the ball. Image 2 catches it."
    assert assemble_full_shots("the girl throws a ball and the dog catches it", parse_full_shots(reply), 8, _PARK) is None
