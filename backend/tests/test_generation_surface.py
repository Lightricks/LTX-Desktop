"""The `surface` label on direct generations: Gen Space or the video editor."""

from __future__ import annotations

from services.analytics import AnalyticsService
from tests.fakes import FakeResponse
from tests.fakes.services import FakeHTTPClient, FakeTaskRunner

_T2V_JSON = {"prompt": "test", "resolution": "540p", "model": "fast", "duration": 5, "fps": 24}


def _record_analytics(test_state) -> FakeHTTPClient:
    http = FakeHTTPClient()
    http.queue("post", FakeResponse(), FakeResponse())
    test_state.analytics = AnalyticsService(
        http=http,
        task_runner=FakeTaskRunner(),
        sink_url="http://127.0.0.1:9/analytics",
        token="sink-token",
    )
    return http


def _started_surface(http: FakeHTTPClient) -> object:
    start = http.calls[0].json_payload
    assert start is not None
    assert start["eventName"] == "generate_started"
    details = start["extraDetails"]
    assert isinstance(details, dict)
    return details["surface"]


def test_editor_video_generation_is_not_recorded_as_genspace(
    client, test_state, create_fake_model_files
) -> None:
    create_fake_model_files()
    http = _record_analytics(test_state)

    r = client.post("/api/generate", json={**_T2V_JSON, "analyticsSurface": "legacy-video-editor"})

    assert r.status_code == 200, r.text
    assert _started_surface(http) == "legacy-video-editor"


def test_editor_image_generation_is_not_recorded_as_genspace(
    client, test_state, create_fake_model_files
) -> None:
    create_fake_model_files(include_zit=True)
    http = _record_analytics(test_state)

    r = client.post("/api/generate-image", json={"prompt": "test", "analyticsSurface": "legacy-video-editor"})

    assert r.status_code == 200, r.text
    assert _started_surface(http) == "legacy-video-editor"
