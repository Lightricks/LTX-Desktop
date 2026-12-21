"""Multiple Subject Reference: the create contract, the GenSpace refusal, the relay and the audio windows."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image

from api_types import parse_lora_catalog
from inference.msr.checkpoint import MsrCheckpoint, SlotEmbedding
from inference.msr.conditioning import audio_reference_items
from inference.msr.prompt_relay import plan_relay, segment_seconds, split_segments, weighted_segment_lengths
from remote.dto import project_remote_spec
from runtime_config.budget_evidence import JobShape
from runtime_config.device_calibration import envelope_for
from runtime_config.eta import estimate_envelope_wall_time, estimate_job_shape_seconds
from tests.lora_catalog_helpers import download_spec

_RECIPE_URL = "/api/generations/ic-lora-recipes/multi-subject-reference"
_GIB = 1024**3
# 720p 5 s at 24 fps runs 1280x704 for 121 frames: 16 latent frames of 40 × 22 tokens.
_OUTPUT_TOKENS = 16 * 880
# Five reference slots of five latent frames each, at the same canvas.
_REFERENCE_TOKENS = 25 * 880


def _png(path: Path) -> Path:
    Image.new("RGB", (64, 48), color=(200, 30, 30)).save(path, format="PNG")
    return path


def _register(client, path: Path) -> str:
    return client.post("/api/assets", json={"path": str(path)}).json()["id"]


def _params() -> dict[str, object]:
    return {
        "prompt": "Image 1 waves at Image 2.",
        "descriptions": "Image 1: a man. Image 2: a woman.",
        "negativePrompt": "",
        "model": "ltx-2.5-fast",
        "resolution": "540p",
        "aspectRatio": "16:9",
        "duration": 5,
        "fps": 24,
        "audioMode": "generated",
        "variantId": "default",
    }


def _install_shipped_entry(fake_services) -> None:
    catalog = Path(__file__).resolve().parents[1] / "runtime_config" / "lora_catalog.json"
    shipped = next(
        entry
        for entry in parse_lora_catalog(catalog.read_text()).ic_loras
        if entry.id == "multi-subject-reference"
    )
    fake_services.lora_catalog_provider._catalog.ic_loras.append(
        shipped.model_copy(update={"download": download_spec("msr.safetensors")})
    )


def test_the_form_prices_one_pass_of_the_output_and_every_reference_slot(
    client, test_state, fake_services, create_fake_model_files
) -> None:
    create_fake_model_files()
    _install_shipped_entry(fake_services)
    test_state.config.system = "Darwin"
    test_state.config.total_ram_bytes = 48 * _GIB
    test_state.config.local_generations_mode = "streaming_models_loading"
    fake_services.gpu_info.mps_pool_bytes = 36 * _GIB
    test_state.state.app_settings.budget_mode = "cautious"

    response = client.post(
        f"{_RECIPE_URL}/memory",
        json={
            "model": "ltx-2.5-fast",
            "resolution": "720p",
            "cells": ["720p"],
            "shape": {"aspectRatio": "16:9", "duration": 5, "fps": 24.0},
        },
    )

    assert response.status_code == 200, response.text
    selected = response.json()["selected"]
    # The pipeline never chunks. The generic IC-LoRA price was one 97-frame window.
    assert selected is not None
    assert selected["windows"] == 1


def test_a_windows_32_gb_card_asks_for_1080p_8s_near_its_measured_peak(
    client, test_state, fake_services, create_fake_model_files
) -> None:
    create_fake_model_files()
    _install_shipped_entry(fake_services)
    test_state.config.system = "Windows"
    test_state.config.vram_gb = 32
    test_state.config.vram_bytes = 32 * _GIB
    test_state.config.total_ram_bytes = 64 * _GIB
    test_state.config.local_generations_mode = "streaming_models_loading"
    test_state.state.app_settings.budget_mode = "cautious"

    response = client.post(
        f"{_RECIPE_URL}/memory",
        json={
            "model": "ltx-2.5-fast",
            "resolution": "1080p",
            "cells": ["1080p"],
            "shape": {"aspectRatio": "16:9", "duration": 8, "fps": 24.0},
        },
    )

    assert response.status_code == 200, response.text
    selected = response.json()["selected"]
    # A 1080p 8 s run with four subjects and a scene reserved 21.8 GiB at peak. The generic
    # IC-LoRA line asked 36.6 GiB and marked every 1080p run over on this card.
    assert selected is not None
    assert 21.8 <= selected["ask_gib"] <= 23.0
    assert selected["confidence"] == "solid"


def test_the_estimate_matches_a_measured_run_and_the_form_and_placeholder_agree() -> None:
    shape = JobShape(
        feature="iclora",
        model_id="ltx-2.5-22b-distilled",
        adapter_id="multi-subject-reference",
        stage_mode="stage_2_lora",
        tiled=False,
        chunked=False,
        seq=_OUTPUT_TOKENS + _REFERENCE_TOKENS,
        canvas_px=1280 * 704,
        windows=1,
        reference_tokens=_REFERENCE_TOKENS,
    )
    # A 720p 5 s run with 4 subjects and a scene took 1,839 s on an M4 Pro. The Fast form on that
    # Mac read 13.0 min for the same cell, which is a machine factor of 2.6.
    form = estimate_job_shape_seconds(
        shape, "streaming_models_loading", system="Darwin", machine_factor=2.6
    )
    placeholder = estimate_envelope_wall_time(
        envelope_for(shape, "streaming_models_loading", 17.13), system="Darwin", machine_factor=2.6
    )

    assert form is not None and placeholder is not None
    assert form == placeholder.seconds
    assert form == pytest.approx(1839, rel=0.05)


def test_create_refuses_a_third_voice(client, tmp_path: Path) -> None:
    image = _register(client, _png(tmp_path / "a.png"))
    voiced = {"image": {"assetId": image}, "audio": {"assetId": image}}
    response = client.post(_RECIPE_URL, json={"params": _params(), "inputs": {"subjects": [voiced] * 3}})
    assert response.status_code == 422
    assert "At most 2 subjects can have a voice clip" in response.json()["message"]


def test_genspace_generate_refuses_the_msr_entry_instead_of_running_it_as_a_video_ic_lora(
    client, fake_services, create_fake_model_files, tmp_path: Path
) -> None:
    create_fake_model_files()
    _install_shipped_entry(fake_services)
    response = client.post(
        "/api/ic-lora/generate",
        json={
            "ic_lora_id": "multi-subject-reference",
            "input_path": str(_png(tmp_path / "a.png")),
            "prompt": "Image 1 waves.",
            "conditioning_type": "custom",
        },
    )
    assert response.status_code == 400
    assert response.json()["code"] == "IC_LORA_UNSUPPORTED_RECIPE"


class _WordTokenizer:
    max_length = 256

    def tokenize_with_weights(self, text: str, return_word_ids: bool = False) -> dict[str, list[tuple[int, int]]]:
        return {"gemma": [(index, 1) for index, _ in enumerate(text.split())]}


def test_a_one_segment_script_gets_no_relay_unless_min_segments_allows_one() -> None:
    tokenizer = _WordTokenizer()
    assert plan_relay(tokenizer, "Image 1: a man.", ["he waves"], latent_frames=16) is None
    plan = plan_relay(tokenizer, "Image 1: a man.", ["he waves"], latent_frames=16, min_segments=1)
    assert plan is not None
    assert len(plan.segments) == 1
    assert plan.segments[0].window == 16 // 2 - 2


def _slot_embedding(dim: int) -> SlotEmbedding:
    return SlotEmbedding(
        frequencies=torch.ones(2),
        weight_in=torch.zeros(3, 5),
        bias_in=torch.zeros(3),
        weight_out=torch.zeros(dim, 3),
        bias_out=torch.zeros(dim),
    )


def test_audio_windows_end_at_the_plugin_times_and_an_empty_slot_does_not_move_the_next_up() -> None:
    checkpoint = MsrCheckpoint(
        image_slots=_slot_embedding(128),
        audio_slots=_slot_embedding(128),
        audio_slot_seconds=5.0,
        audio_end_margin_seconds=0.04,
    )
    long_clip = torch.zeros(1, 8, 400, 16)
    items = audio_reference_items(
        {1: long_clip, 3: torch.zeros(1, 8, 20, 16)},
        checkpoint=checkpoint,
        image_slot_count=3,
        device=torch.device("cpu"),
    )
    first_end = float(items[0].positions[0, 0, -1, 1])
    third_end = float(items[1].positions[0, 0, -1, 1])
    assert abs(first_end - (-10.04)) < 1e-4
    assert abs(third_end - (-0.04)) < 1e-4
    # A clip longer than its window loses its tail and stays inside the 5 s window.
    assert items[0].patchified.shape[1] < 400
    assert float(items[0].positions[0, 0, 0, 0]) >= -15.04 - 1e-4


def test_remote_keeps_subject_voices_on_their_slots_and_drops_the_list_for_a_path_shaped_id() -> None:
    spec = project_remote_spec(
        {
            "params": {"prompt": "p", "descriptions": "Image 1: a man."},
            "inputs": {
                "subjects": [{"image": {"assetId": "a"}}, {"image": {"assetId": "b"}, "audio": {"assetId": "v"}}],
                "scene": {"assetId": "s"},
            },
        }
    )
    assert spec.inputs is not None and spec.inputs.subjects is not None
    assert [(item.image.assetId, item.audio and item.audio.assetId) for item in spec.inputs.subjects] == [
        ("a", None),
        ("b", "v"),
    ]
    assert spec.params.descriptions == "Image 1: a man."
    # Dropping only the bad entry would move subject 2 into slot 1 and its voice with it.
    spoiled = project_remote_spec(
        {"params": {}, "inputs": {"subjects": [{"image": {"assetId": "/etc/passwd"}}, {"image": {"assetId": "b"}}]}}
    )
    assert spoiled.inputs is None or spoiled.inputs.subjects is None


# --- Shot length tags ---


def test_a_length_tag_is_read_and_dropped_from_the_text() -> None:
    script = "[3s] Wide shot. | The camera cuts to a close-up. | [2.5 s] Insert of the cup."
    assert split_segments(script) == ["Wide shot.", "The camera cuts to a close-up.", "Insert of the cup."]
    assert segment_seconds(script) == [3.0, None, 2.5]


def test_tagged_shots_get_frames_in_proportion_and_untagged_ones_the_average() -> None:
    # 4 s, untagged (average of 4 and 2 = 3), 2 s over 27 latent frames: 12, 9, 6.
    assert weighted_segment_lengths([4.0, None, 2.0], 27) == [12, 9, 6]
    assert sum(weighted_segment_lengths([1.0, 7.0, 1.0, 3.0], 31)) == 31


def test_untagged_shots_share_the_time_the_tags_leave() -> None:
    # Bug caught: one [4s] tag and three untagged shots on a 10 s clip gave every shot 2.5 s.
    assert weighted_segment_lengths([4.0, None, None, None], 30, clip_seconds=10.0) == [12, 6, 6, 6]
    # Tags that fill the clip leave nothing to share: untagged shots fall back to the average.
    assert weighted_segment_lengths([6.0, 4.0, None], 30, clip_seconds=10.0) == [12, 8, 10]


def test_a_tiny_shot_still_gets_one_frame() -> None:
    lengths = weighted_segment_lengths([20.0, 0.1, 0.1], 10)
    assert min(lengths) >= 1 and sum(lengths) == 10


def test_untagged_shots_never_lose_their_frames_to_ceiling_division() -> None:
    # Bug caught: five untagged shots over 16 latent frames get [4, 4, 4, 4, 0], so the last
    # shot's mask is skipped although there are frames for every shot.
    from inference.msr.prompt_relay import segment_lengths

    assert segment_lengths(5, 16) == [4, 3, 3, 3, 3]
    # The authors' split stays where every shot already gets a frame.
    assert segment_lengths(3, 31) == [11, 11, 9]
    assert segment_lengths(4, 16) == [4, 4, 4, 4]


@pytest.mark.parametrize("seconds", [None, [1.0, None, None, None]])
def test_more_shots_than_latent_frames_is_refused(seconds: list[float | None] | None) -> None:
    # Bug caught: shots past the last frame get an empty mask and silently vanish.
    from inference.msr.prompt_relay import segment_lengths

    with pytest.raises(ValueError, match="4 shots, but this clip has room for 3"):
        if seconds is None:
            segment_lengths(4, 3)
        else:
            weighted_segment_lengths(seconds, 3, clip_seconds=1.0)


def test_relay_shares_the_requested_length_not_the_frame_grid_span() -> None:
    # Bug caught: 241 frames / 24 fps is 10.04 s, so with [6s] A | [4s] B | C the untagged shot
    # gets the 0.04 s residue instead of the average of the tagged ones.
    from inference.msr.msr_pipeline_protocol import MsrInputs
    from inference.msr.pipeline import relay_clip_seconds

    request = MsrInputs(descriptions="d", script="[6s] A | [4s] B | C", subjects=["a.png"], clip_seconds=10.0)
    clip = relay_clip_seconds(request, 241, 24.0)

    assert clip == 10.0
    assert weighted_segment_lengths(segment_seconds(request.script), 31, clip) == [13, 8, 10]
    # A request without a length uses the span of the frame grid: 240 frame steps.
    assert relay_clip_seconds(replace(request, clip_seconds=None), 241, 24.0) == 10.0


@pytest.mark.parametrize("script", [" | | ", "[3s] | [2s]"])
def test_create_refuses_a_script_with_no_shots(client, tmp_path: Path, script: str) -> None:
    # Bug caught: a script with text but no shot reaches model loading and text encoding first.
    image = _register(client, _png(tmp_path / "a.png"))
    params = {**_params(), "prompt": script}

    response = client.post(_RECIPE_URL, json={"params": params, "inputs": {"subjects": [{"image": {"assetId": image}}]}})

    assert response.status_code == 422
    assert "The script has no shots" in response.json()["message"]


@pytest.mark.parametrize("script", [" | | ", "[3s] | [2s]"])
def test_a_stored_job_with_no_shots_fails_validation_before_it_runs(script: str) -> None:
    # Bug caught: a stored or retried job re-runs the load and encode before the pipeline refuses.
    from pydantic import ValidationError

    from api_types import IcLoraMsrStoredParams, require_shots

    assert require_shots("[3s] Image 1 waves") == "[3s] Image 1 waves"
    with pytest.raises(ValidationError, match="The script has no shots"):
        IcLoraMsrStoredParams.model_validate({**_params(), "prompt": script})
