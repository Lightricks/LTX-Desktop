"""Enhance on the assistant's local Qwen: the "qwen" provider and the local-model setting."""

from __future__ import annotations

from starlette.testclient import TestClient

from remote.app import create_remote_app
from tests.http_error_assertions import assert_http_error

# 2.3's Gemma 3 encoder doubles as the local Gemma enhancer.
_LOCAL_ENHANCER_MODEL_ID = "ltx-2.3-22b-distilled-1.1"
_QWEN = "qwen3.5:9b"
_SCRIPT = (
    "Wide shot of the beach. Image 1 stands on the left. Image 2 on the right. | "
    'Close-up of Image 1. Audio 1 (Image 1): "This beach will be your grave!"'
)


def test_picking_qwen_runs_qwen_not_gemma(client, fake_services, create_fake_model_files):
    create_fake_model_files(model_id=_LOCAL_ENHANCER_MODEL_ID)
    fake_services.qwen_enhancer.enhanced_prompt = "rewritten by qwen"

    r = client.post("/api/enhance-prompt", json={"prompt": "a cat", "provider": "qwen"})

    assert r.status_code == 200, r.text
    assert r.json()["enhancedPrompt"] == "rewritten by qwen"
    assert fake_services.qwen_enhancer.enhance_t2v_calls[0]["prompt"] == "a cat"
    assert fake_services.prompt_enhancer_pipeline.enhance_t2v_calls == []


def test_qwen_not_downloaded_is_refused_instead_of_running_gemma(
    client, fake_services, create_fake_model_files
):
    create_fake_model_files(model_id=_LOCAL_ENHANCER_MODEL_ID)
    fake_services.assistant_models.models.clear()

    r = client.post("/api/enhance-prompt", json={"prompt": "a cat", "provider": "qwen"})

    assert_http_error(
        r,
        status_code=409,
        code="LOCAL_QWEN_NOT_AVAILABLE",
        message="Download Qwen in Settings > Models to enhance with it.",
    )
    assert fake_services.prompt_enhancer_pipeline.enhance_t2v_calls == []


def test_qwen_enhance_waits_for_a_running_generation(
    client, test_state, fake_services, create_fake_model_files
):
    create_fake_model_files(model_id=_LOCAL_ENHANCER_MODEL_ID)
    test_state.pipelines.load_gpu_pipeline("fast")
    test_state.generation.start_generation("gen-1")

    r = client.post("/api/enhance-prompt", json={"prompt": "a cat", "provider": "qwen"})

    assert r.status_code == 409
    assert fake_services.qwen_enhancer.enhance_t2v_calls == []


def test_status_reports_qwen_only_when_it_and_its_runtime_are_there(client, fake_services):
    assert client.get("/api/prompt-enhancer").json()["qwenEnhancementSupported"] is True

    fake_services.assistant_models.available = False
    assert client.get("/api/prompt-enhancer").json()["qwenEnhancementSupported"] is False

    fake_services.assistant_models.available = True
    fake_services.assistant_models.models.clear()
    assert client.get("/api/prompt-enhancer").json()["qwenEnhancementSupported"] is False


def test_the_local_default_follows_the_setting_and_falls_back_to_gemma(
    client, test_state, fake_services, create_fake_model_files
):
    create_fake_model_files(model_id=_LOCAL_ENHANCER_MODEL_ID)
    test_state.state.app_settings.local_prompt_enhancer = "qwen"
    assert client.get("/api/prompt-enhancer").json()["defaultProvider"] == "qwen"

    fake_services.assistant_models.models.clear()
    assert client.get("/api/prompt-enhancer").json()["defaultProvider"] == "local"


def test_the_remote_default_runs_on_the_local_model_the_setting_picks(
    test_state, fake_services, create_fake_model_files
):
    create_fake_model_files(model_id=_LOCAL_ENHANCER_MODEL_ID)
    test_state.state.app_settings.gemini_api_key = ""
    test_state.state.app_settings.local_prompt_enhancer = "qwen"
    app = create_remote_app(handler=test_state, remote_token="pair-token")

    with TestClient(app) as remote:
        r = remote.post(
            "/api/enhance-prompt",
            headers={"Authorization": "Bearer pair-token"},
            json={"prompt": "a cat"},
        )

    assert r.status_code == 200, r.text
    assert len(fake_services.qwen_enhancer.enhance_t2v_calls) == 1
    assert fake_services.prompt_enhancer_pipeline.enhance_t2v_calls == []


def test_auto_enhance_on_generate_runs_on_qwen_when_the_setting_picks_it(
    client, test_state, fake_services, create_fake_model_files
):
    create_fake_model_files(model_id=_LOCAL_ENHANCER_MODEL_ID)
    settings = test_state.state.app_settings
    settings.active_ltx_model_id = _LOCAL_ENHANCER_MODEL_ID
    settings.use_local_text_encoder = True
    settings.local_prompt_enhancer = "qwen"
    fake_services.qwen_enhancer.enhanced_prompt = "a caption by qwen"

    r = client.post(
        "/api/generate",
        json={"prompt": "test", "resolution": "540p", "model": "fast", "duration": 5, "fps": 24},
    )

    assert r.status_code == 200, r.text
    assert fake_services.qwen_enhancer.enhance_t2v_calls[0]["prompt"] == "test"
    assert fake_services.prompt_enhancer_pipeline.enhance_t2v_calls == []
    assert fake_services.fast_video_pipeline.generate_calls[0]["prompt"] == "a caption by qwen"


def test_the_local_model_setting_is_saved(client, test_state):
    r = client.post("/api/settings", json={"localPromptEnhancer": "qwen"})

    assert r.status_code == 200, r.text
    assert test_state.state.app_settings.local_prompt_enhancer == "qwen"
    assert client.get("/api/settings").json()["localPromptEnhancer"] == "qwen"


def test_msr_script_enhance_on_qwen_starts_qwen_once(client, fake_services, create_fake_model_files):
    create_fake_model_files(include_prompt_enhancer=True)

    r = client.post("/api/msr/enhance-script", json={"script": _SCRIPT, "provider": "qwen", "seconds": 6})

    assert r.status_code == 200, r.text
    qwen = fake_services.qwen_enhancer
    assert qwen.loaded_blocks == 1 and all(call["held"] for call in qwen.enhance_t2v_calls)
    assert fake_services.prompt_enhancer_pipeline.enhance_t2v_calls == []
