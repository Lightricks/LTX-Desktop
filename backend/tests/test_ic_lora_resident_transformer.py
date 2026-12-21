"""Per-job transformer residency for a two-stage IC-LoRA job with a full load on CUDA.

Each test names the bug it catches.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from handlers.ic_lora_handler import IcLoraHandler
from runtime_config.budget_decision import LoadMode
from runtime_config.ic_lora_stage_mode import IcLoraStageMode


@pytest.mark.parametrize(
    ("stage_mode", "load_mode", "device", "expected"),
    [
        (IcLoraStageMode.STAGE_2_LORA, "full_models_loading", "cuda", True),
        (IcLoraStageMode.STAGE_1_LORA, "full_models_loading", "cuda", True),
        (IcLoraStageMode.SINGLE_STAGE, "full_models_loading", "cuda", False),
        (IcLoraStageMode.STAGE_2_LORA, "streaming_models_loading", "cuda", False),
        (IcLoraStageMode.STAGE_2_LORA, "full_models_loading", "mps", False),
    ],
)
def test_resident_transformer_only_for_two_stage_full_cuda(
    stage_mode: IcLoraStageMode, load_mode: LoadMode, device: str, expected: bool
) -> None:
    # Bug caught: residency turns on for a single-stage, streaming, or Mac job, which it does not help.
    handler = SimpleNamespace(config=SimpleNamespace(device=torch.device(device)))

    assert IcLoraHandler._resident_transformer(handler, stage_mode, load_mode) is expected  # type: ignore[arg-type]  # noqa: SLF001


def test_resident_transformer_logs_the_decision(caplog) -> None:
    # Bug caught: the decision line is missing, or it does not show the gate that turned residency off.
    handler = SimpleNamespace(config=SimpleNamespace(device=torch.device("cuda")))

    with caplog.at_level("INFO"):
        IcLoraHandler._resident_transformer(handler, IcLoraStageMode.SINGLE_STAGE, "full_models_loading")  # type: ignore[arg-type]  # noqa: SLF001

    assert "[ic-lora] resident transformer off (stages=single_stage, load=full_models_loading" in caplog.text


def test_start_generation_enables_residency_for_one_job(
    test_state, create_fake_model_files, monkeypatch
) -> None:
    # Bug caught: the per-job flag does nothing with the setting off, or it stays on for the next job.
    pushed: list[bool] = []
    monkeypatch.setattr("handlers.generation_handler.transformer_residency.set_enabled", pushed.append)
    monkeypatch.delenv("DIFFUSION_STAGE_CACHE_ENABLED", raising=False)
    create_fake_model_files()
    test_state.state.app_settings.diffusion_stage_cache_enabled = False
    test_state.pipelines.load_gpu_pipeline("fast")
    generation = test_state.generation

    generation.start_generation("ic-lora", resident_transformer=True)
    generation.complete_generation("/out.mp4")
    generation.start_generation("next")
    generation.complete_generation("/out.mp4")

    assert pushed == [True, False]


def test_explicit_env_off_refuses_the_per_job_request(
    test_state, create_fake_model_files, monkeypatch, caplog
) -> None:
    # Bug caught: DIFFUSION_STAGE_CACHE_ENABLED=0 cannot turn off the per-job IC-LoRA residency.
    pushed: list[bool] = []
    monkeypatch.setattr("handlers.generation_handler.transformer_residency.set_enabled", pushed.append)
    monkeypatch.setenv("DIFFUSION_STAGE_CACHE_ENABLED", "0")
    create_fake_model_files()
    test_state.state.app_settings.diffusion_stage_cache_enabled = False
    test_state.pipelines.load_gpu_pipeline("fast")

    with caplog.at_level("INFO"):
        test_state.generation.start_generation("ic-lora", resident_transformer=True)

    assert pushed == [False]
    assert "job request refused for generation ic-lora" in caplog.text


@pytest.mark.parametrize("per_job", [False, True])
def test_explicit_env_off_overrides_the_settings_toggle(
    test_state, create_fake_model_files, monkeypatch, caplog, per_job: bool
) -> None:
    # Bug caught: a saved Settings value of true turns residency on in a run meant to be off.
    pushed: list[bool] = []
    monkeypatch.setattr("handlers.generation_handler.transformer_residency.set_enabled", pushed.append)
    monkeypatch.setenv("DIFFUSION_STAGE_CACHE_ENABLED", "0")
    create_fake_model_files()
    test_state.state.app_settings.diffusion_stage_cache_enabled = True
    test_state.pipelines.load_gpu_pipeline("fast")

    with caplog.at_level("INFO"):
        test_state.generation.start_generation("job", resident_transformer=per_job)

    assert pushed == [False]
    assert "on for generation" not in caplog.text
    refused = "Settings toggle and job request" if per_job else "Settings toggle"
    assert f"{refused} refused for generation job (DIFFUSION_STAGE_CACHE_ENABLED=0)" in caplog.text


def test_start_generation_logs_why_residency_is_on(
    test_state, create_fake_model_files, monkeypatch, caplog
) -> None:
    # Bug caught: the log gives the wrong reason, or it claims residency for a job that has it off.
    monkeypatch.setattr("handlers.generation_handler.transformer_residency.set_enabled", lambda _: None)
    monkeypatch.delenv("DIFFUSION_STAGE_CACHE_ENABLED", raising=False)
    create_fake_model_files()
    test_state.pipelines.load_gpu_pipeline("fast")
    generation = test_state.generation
    settings = test_state.state.app_settings
    lines: list[str] = []

    for setting_on, per_job in ((False, True), (True, False), (False, False)):
        settings.diffusion_stage_cache_enabled = setting_on
        caplog.clear()
        with caplog.at_level("INFO"):
            generation.start_generation("job", resident_transformer=per_job)
        generation.complete_generation("/out.mp4")
        lines.append(caplog.text)

    assert "on for generation job (requested by the job)" in lines[0]
    assert "on for generation job (Settings toggle)" in lines[1]
    assert "on for generation" not in lines[2]
