"""Multiple Subject Reference through the real queued executor, with a fake MSR pipeline.

The app is built without injected executors, so create, the queue, ``IcLoraMsrRecipeExecutor``,
``IcLoraHandler.generate_msr_reserved`` and ``PipelinesHandler.load_msr`` all run for real.
Only the pipeline is fake (``FakeMsrPipeline``). Each test names the bug it catches.
"""

from __future__ import annotations

import time
import wave
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from starlette.testclient import TestClient

from api_types import parse_lora_catalog
from app_factory import create_app
from app_handler import ServiceBundle
from handlers.base import resolve_models_dir
from inference.interrupt import GenerationCancelledError
from inference.msr.msr_pipeline_protocol import MsrInputError, MsrInputs
from runtime_config.model_download_specs import resolve_ic_lora_path
from services.sqlite_store import SqliteStore
from state import build_initial_state, set_state_service_for_tests
from state.app_state_types import HfAuthenticated
from tests.conftest import TEST_ADMIN_TOKEN
from tests.lora_catalog_helpers import download_spec

_RECIPE_URL = "/api/generations/ic-lora-recipes/multi-subject-reference"
_LOCAL_2_5 = "ltx-2.5-22b-distilled"
_WEIGHTS = "msr.safetensors"
_TERMINAL = {"succeeded", "failed", "cancelled"}


def _real_app(test_state, fake_services, default_app_settings):
    handler = build_initial_state(
        test_state.config,
        default_app_settings,
        service_bundle=ServiceBundle(
            http=fake_services.http,
            gpu_cleaner=fake_services.gpu_cleaner,
            model_downloader=fake_services.model_downloader,
            lora_catalog_provider=fake_services.lora_catalog_provider,
            gpu_info=fake_services.gpu_info,
            video_processor=fake_services.video_processor,
            text_encoder=fake_services.text_encoder,
            task_runner=fake_services.task_runner,
            ltx_api_client=fake_services.ltx_api_client,
            zit_api_client=fake_services.zit_api_client,
            fast_video_pipeline_class=type(fake_services.fast_video_pipeline),
            image_generation_pipeline_class=type(fake_services.image_generation_pipeline),
            ic_lora_pipeline_class=type(fake_services.ic_lora_pipeline),
            msr_pipeline_class=type(fake_services.msr_pipeline),
            depth_processor_pipeline_class=type(fake_services.depth_processor_pipeline),
            pose_processor_pipeline_class=type(fake_services.pose_processor_pipeline),
            a2v_pipeline_class=type(fake_services.a2v_pipeline),
            retake_pipeline_class=type(fake_services.retake_pipeline),
            prompt_enhancer_pipeline_class=type(fake_services.prompt_enhancer_pipeline),
            store=SqliteStore(test_state.config.app_data_dir),
        ),
    )
    handler.state.app_settings.active_ltx_model_id = _LOCAL_2_5
    handler.state.hf_auth_state = HfAuthenticated(access_token="fake-hf-token", expires_at=1e18)
    set_state_service_for_tests(handler)
    return create_app(handler=handler, admin_token=TEST_ADMIN_TOKEN), handler


class _Tokenizer:
    """Stands in for the Gemma tokenizer: the fake checkpoint files have none to read."""

    max_length = 1024

    def tokenize_with_weights(self, text: str, return_word_ids: bool = False) -> dict[str, list[tuple[int, int]]]:
        del return_word_ids
        return {"gemma": [(index, 1) for index, _ in enumerate(text.split())]}


@pytest.fixture
def msr_app(test_state, fake_services, create_fake_model_files, default_app_settings, monkeypatch):
    monkeypatch.setattr("inference.msr.pipeline.load_tokenizer", lambda _root: _Tokenizer())
    create_fake_model_files(model_id=_LOCAL_2_5)
    catalog = Path(__file__).resolve().parents[1] / "runtime_config" / "lora_catalog.json"
    shipped = next(e for e in parse_lora_catalog(catalog.read_text()).ic_loras if e.id == "multi-subject-reference")
    fake_services.lora_catalog_provider._catalog.ic_loras.append(  # noqa: SLF001
        shipped.model_copy(update={"download": download_spec(_WEIGHTS)})
    )
    weights = resolve_ic_lora_path(resolve_models_dir(test_state.state, test_state.config), shipped.id, _WEIGHTS)
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"weights")
    app, handler = _real_app(test_state, fake_services, default_app_settings)
    with TestClient(app) as client:
        yield client, handler


def _png(path: Path) -> Path:
    Image.new("RGB", (64, 48), color=(200, 30, 30)).save(path, format="PNG")
    return path


def _wav(path: Path) -> Path:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16_000)
        wav_file.writeframes(b"\x00\x00" * 16_000)
    return path


def _asset(client: TestClient, path: Path) -> str:
    response = client.post("/api/assets", json={"path": str(path)})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _params(**overrides: object) -> dict[str, object]:
    return {
        "prompt": "[3s] Image 1 waves | [2s] Image 2 answers",
        "descriptions": "Image 1: a man. Image 2: a woman.",
        "negativePrompt": "",
        "model": "ltx-2.5-fast",
        "resolution": "540p",
        "aspectRatio": "16:9",
        "duration": 5,
        "fps": 24,
        "audioMode": "generated",
        "variantId": "default",
        "seed": 7,
        **overrides,
    }


def _create(client: TestClient, inputs: dict[str, Any], **params: object) -> str:
    response = client.post(_RECIPE_URL, json={"params": _params(**params), "inputs": inputs})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _wait(client: TestClient, generation_id: str, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        generation = client.get(f"/api/generations/{generation_id}").json()
        if generation["status"] in _TERMINAL:
            return generation
        time.sleep(0.02)
    raise AssertionError(f"generation {generation_id} still {generation['status']}")


def test_create_execute_complete_keeps_a_subject_2_voice_on_subject_2(msr_app, fake_services, tmp_path: Path) -> None:
    # Bug caught: a voice on Subject 2 with a silent Subject 1 moves to slot 1, or the run
    # loses the requested length the relay planner shares between shots.
    client, _handler = msr_app
    man, woman = _asset(client, _png(tmp_path / "man.png")), _asset(client, _png(tmp_path / "woman.png"))
    voice = _asset(client, _wav(tmp_path / "voice.wav"))

    generation = _wait(
        client,
        _create(client, {"subjects": [{"image": {"assetId": man}}, {"image": {"assetId": woman}, "audio": {"assetId": voice}}]}),
    )

    assert generation["status"] == "succeeded", generation
    (call,) = fake_services.msr_pipeline.generate_calls
    inputs: MsrInputs = call["inputs"]
    path_of = {asset: client.get(f"/api/assets/{asset}").json()["path"] for asset in (man, woman, voice)}
    assert inputs.audio_refs == {2: path_of[voice]}
    assert list(inputs.subjects) == [path_of[man], path_of[woman]]
    assert inputs.clip_seconds == 5.0
    assert call["seed"] == 7
    outputs = generation.get("outputs") or []
    assert len(outputs) == 1 and Path(outputs[0]["path"]).is_file()


@pytest.mark.parametrize("stops_at_interrupt", [True, False], ids=["stops", "finishes-anyway"])
def test_cancel_during_execution_publishes_no_output(
    msr_app, fake_services, tmp_path: Path, stops_at_interrupt: bool
) -> None:
    # Bug caught: a job cancelled mid-run publishes a partial output, or the file a pipeline
    # that ran past the cancel still wrote.
    client, _handler = msr_app
    image = _asset(client, _png(tmp_path / "man.png"))
    started: list[str] = []

    def cancel_mid_run() -> None:
        response = client.post(f"/api/generations/{started[0]}/cancel")
        assert response.status_code in (200, 202), response.text

    fake_services.msr_pipeline.on_generate = cancel_mid_run
    if stops_at_interrupt:
        fake_services.msr_pipeline.raise_on_generate = GenerationCancelledError()
    started.append(_create(client, {"subjects": [{"image": {"assetId": image}}]}))

    generation = _wait(client, started[0])

    assert generation["status"] == "cancelled", generation
    assert not generation.get("outputs")


def test_a_retry_after_an_input_was_removed_fails_with_an_actionable_error(
    msr_app, fake_services, tmp_path: Path
) -> None:
    # Bug caught: a retry whose voice clip is gone reaches the pipeline, or leaves the job
    # queued with no reason.
    client, _handler = msr_app
    image = _asset(client, _png(tmp_path / "man.png"))
    voice = _asset(client, _wav(tmp_path / "voice.wav"))
    fake_services.msr_pipeline.raise_on_generate = RuntimeError("first attempt failed")
    generation_id = _create(client, {"subjects": [{"image": {"assetId": image}, "audio": {"assetId": voice}}]})
    assert _wait(client, generation_id)["status"] == "failed"
    fake_services.msr_pipeline.raise_on_generate = None
    Path(client.get(f"/api/assets/{voice}").json()["path"]).unlink()

    retried = client.post(f"/api/generations/{generation_id}/retry")
    assert retried.status_code == 200, retried.text
    generation = _wait(client, generation_id)

    assert generation["status"] == "failed", generation
    # Terminal, with the queue's own missing-input code: the retry never reached the pipeline.
    assert generation["error_code"] == "INPUT_MISSING", generation
    assert len(fake_services.msr_pipeline.generate_calls) == 1


@pytest.mark.parametrize(
    ("error", "user_fixable"),
    [(MsrInputError("Image 1 could not be read as an image: man.png"), True), (ValueError("Invalid slot embedding input shape"), False)],
)
def test_only_an_msr_input_error_is_reported_as_the_users_to_fix(
    msr_app, fake_services, tmp_path: Path, error: Exception, user_fixable: bool, caplog
) -> None:
    # Bug caught: a checkpoint or tensor-shape ValueError is shown as the user's input error.
    client, _handler = msr_app
    image = _asset(client, _png(tmp_path / "man.png"))
    fake_services.msr_pipeline.raise_on_generate = error

    generation = _wait(client, _create(client, {"subjects": [{"image": {"assetId": image}}]}))

    assert generation["status"] == "failed", generation
    # The handler answers 400 with the message as it is for a user's input, and 500 with a
    # "Generation error:" prefix for an internal failure. Both reach the queue as the detail.
    detail = str(error) if user_fixable else f"Generation error: {error}"
    assert f"capability error: {detail}" in caplog.text, caplog.text


def test_create_refuses_an_image_as_a_subjects_voice(msr_app, fake_services, tmp_path: Path) -> None:
    # Bug caught: an image in the audio field passes create (only the voice count is checked)
    # and fails later in the queue, or reaches the audio decoder.
    client, _handler = msr_app
    image = _asset(client, _png(tmp_path / "man.png"))

    response = client.post(
        _RECIPE_URL,
        json={"params": _params(), "inputs": {"subjects": [{"image": {"assetId": image}, "audio": {"assetId": image}}]}},
    )

    assert response.status_code == 422, response.text
    assert response.json() == {
        "code": "INVALID_GENERATION_SPEC",
        "message": "Subject 1 voice clip must reference an audio asset",
    }
    assert fake_services.msr_pipeline.generate_calls == []


def test_create_refuses_a_prompt_the_encoder_would_cut_short(msr_app, fake_services, tmp_path: Path) -> None:
    # Bug caught: descriptions and script that together pass each character limit but not the
    # encoder's token limit wait in the queue, then fail at the run.
    client, _handler = msr_app
    image = _asset(client, _png(tmp_path / "man.png"))
    # Under the 4,000-character field limit, over the 1,024 tokens of the (fake) tokenizer.
    long_script = " ".join(["a"] * _Tokenizer.max_length)

    response = client.post(
        _RECIPE_URL, json={"params": _params(prompt=long_script), "inputs": {"subjects": [{"image": {"assetId": image}}]}}
    )

    assert response.status_code == 422, response.text
    assert response.json() == {
        "code": "INVALID_GENERATION_SPEC",
        "message": "The prompt is too long. Shorten the descriptions or the script.",
    }
    assert fake_services.msr_pipeline.generate_calls == []


def test_a_run_with_roles_reads_composed_lines_and_an_older_run_reads_its_text(
    msr_app, fake_services, tmp_path: Path
) -> None:
    # Bug caught: the role toggle and the Style field never reached the model, or an older run,
    # saved with its role words and style already in the text, got them a second time.
    client, _handler = msr_app
    man, cup = _asset(client, _png(tmp_path / "man.png")), _asset(client, _png(tmp_path / "cup.png"))
    inputs = {"subjects": [{"image": {"assetId": man}}, {"image": {"assetId": cup}}]}
    typed = "Image 1: tall man, grey coat\nImage 2: red mug, round shape"
    old_text = "Image 1: Character, tall man, anime style, realistic texture."

    new_run = _wait(client, _create(client, inputs, descriptions=typed, roles=["character", "object"], style="anime style"))
    old_run = _wait(client, _create(client, inputs, descriptions=old_text))

    assert new_run["status"] == "succeeded" and old_run["status"] == "succeeded", (new_run, old_run)
    new_call, old_call = fake_services.msr_pipeline.generate_calls
    assert new_call["inputs"].descriptions.splitlines() == [
        "Image 1: Character, tall man, grey coat, anime style, realistic texture.",
        "Image 2: Object, red mug, round shape, anime style, realistic texture.",
    ]
    assert old_call["inputs"].descriptions == old_text


def test_clothing_the_script_puts_on_a_subject_is_added_at_generation_not_to_the_saved_text(
    msr_app, fake_services, tmp_path: Path
) -> None:
    # Bug caught: a garment only in its own line lands on whoever is nearest; and a restored run
    # showed the added clothing as the user's own words.
    client, _handler = msr_app
    ids = [_asset(client, _png(tmp_path / f"{name}.png")) for name in ("man", "dog", "cape")]
    typed = "Image 1: tall man\nImage 2: small dog\nImage 3: red cape, square shape"
    script = "[3s] Image 1 wearing Image 3 waves | [2s] Image 2 barks"

    generation = _wait(
        client,
        _create(
            client,
            {"subjects": [{"image": {"assetId": asset}} for asset in ids]},
            prompt=script,
            descriptions=typed,
            roles=["character", "character", "object"],
        ),
    )

    assert generation["status"] == "succeeded", generation
    (call,) = fake_services.msr_pipeline.generate_calls
    assert call["inputs"].descriptions.splitlines()[0] == (
        "Image 1: Character, tall man, wearing Image 3, red cape, realistic texture."
    )
    assert generation["spec"]["params"]["descriptions"] == typed
