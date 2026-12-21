"""The Multiple Subject Reference Descriptions: Fill's one call, its reply, and the run's text."""

from __future__ import annotations

from services.prompt_enhancement.msr_descriptions import (
    PLACEHOLDER,
    compose_msr_descriptions,
    parse_fill_reply,
)


def _ingest(client, make_test_image, tmp_path, name: str) -> str:
    path = tmp_path / name
    path.write_bytes(make_test_image().getvalue())
    return client.post("/api/assets", json={"path": str(path)}).json()["id"]


def test_fill_asks_once_for_every_image_and_returns_one_body_per_box(
    client, fake_services, create_fake_model_files, make_test_image, tmp_path
) -> None:
    # Bug caught: Fill asked once per image, plus a yes/no question per object, so three
    # images took four or five calls while Generate waited.
    create_fake_model_files(include_prompt_enhancer=True)
    first, second, scene = (_ingest(client, make_test_image, tmp_path, f"{name}.png") for name in "abc")
    pipeline = fake_services.prompt_enhancer_pipeline
    pipeline.enhanced_prompt = (
        "Image 1: old woman, silver hair\nImage 2: boy, grey hoodie\nImage 3: kitchen, warm light\n"
        "Style: photorealistic cinematic style"
    )

    response = client.post(
        "/api/msr/describe-references",
        json={"subjectAssetIds": [first, second], "sceneAssetId": scene, "provider": "local"},
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "subjects": ["old woman, silver hair", "boy, grey hoodie"],
        "scene": "kitchen, warm light",
        "style": "photorealistic cinematic style",
        "roles": [None, None],
    }
    (call,) = pipeline.enhance_video_frames_calls
    assert len(call["frame_paths"]) == 3 and call["role"] == "references"
    assert len(pipeline.created_with) == 1 and pipeline.loaded_blocks == 1


def test_a_box_refresh_sends_its_one_image_and_a_scene_refresh_sends_no_subject(
    client, fake_services, create_fake_model_files, make_test_image, tmp_path
) -> None:
    # Bug caught: a scene's refill also sent a subject, so the model described the subject.
    create_fake_model_files(include_prompt_enhancer=True)
    scene = _ingest(client, make_test_image, tmp_path, "scene.png")
    pipeline = fake_services.prompt_enhancer_pipeline
    pipeline.enhanced_prompt = "Image 1: rainy diner, red booths\nStyle: cinematic"

    response = client.post(
        "/api/msr/describe-references",
        json={"sceneAssetId": scene, "provider": "local"},
    )

    assert response.status_code == 200, response.text
    assert response.json()["subjects"] == [] and response.json()["scene"] == "rainy diner, red booths"
    (call,) = pipeline.enhance_video_frames_calls
    assert len(call["frame_paths"]) == 1


def test_a_reply_that_skips_or_reorders_numbers_lands_each_line_in_its_box() -> None:
    # Bug caught: lines were taken in reply order, so a swapped or missing line put one
    # subject's description in another's box.
    reply = "Image 3: park, tall trees\nImage 1: girl, red coat\nStyle: anime"

    filled = parse_fill_reply(reply, 3, scene_index=2)

    assert filled.bodies == ["girl, red coat", PLACEHOLDER, "park, tall trees"]


def test_fill_keeps_role_words_and_style_out_of_the_lines_and_moves_the_style_to_its_field() -> None:
    # Bug caught: the model's role word and style tag stayed in the box, and the run then
    # carried them twice, or a role the user toggled was overwritten by the text.
    reply = (
        "Image 1: Character, fox, orange fur, studio lighting, 3D animated feature-film style, realistic texture\n"
        "Image 2: Object: wooden sword, no markings, warm 3D style"
    )

    filled = parse_fill_reply(reply, 2, scene_index=None)

    assert filled.bodies == ["fox, orange fur", "wooden sword"]
    assert filled.style == "3D animated feature-film style"


def test_each_line_gets_the_style_once_even_when_it_already_ends_with_it() -> None:
    # Bug caught: a line the user left ending in the style got it a second time.
    text = "Image 1: girl, red coat, anime style\nImage 2: Scene, park"

    composed = compose_msr_descriptions(text, ["character"], "anime style", script="")

    assert composed.splitlines() == [
        "Image 1: Character, girl, red coat, anime style, realistic texture.",
        "Image 2: Scene, park, anime style, realistic texture.",
    ]


def test_stop_during_fill_returns_409_and_frees_the_slot(
    client, test_state, fake_services, create_fake_model_files, make_test_image, tmp_path
) -> None:
    # Bug caught: a Stop during Fill was lost and the reply still filled the boxes.
    create_fake_model_files(include_prompt_enhancer=True)
    ids = [_ingest(client, make_test_image, tmp_path, f"{name}.png") for name in "ab"]
    pipeline = fake_services.prompt_enhancer_pipeline
    pipeline.enhanced_prompt = "Image 1: man\nImage 2: woman"
    pipeline.on_video_frames = test_state.generation.cancel_generation
    body = {"subjectAssetIds": ids, "provider": "local"}

    stopped = client.post("/api/msr/describe-references", json=body)
    pipeline.on_video_frames = None
    again = client.post("/api/msr/describe-references", json=body)

    assert stopped.status_code == 409 and stopped.json()["code"] == "ENHANCE_CANCELLED"
    assert again.status_code == 200, again.text
