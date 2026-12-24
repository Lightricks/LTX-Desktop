"""Pause and Resume of the generation queue, through the real AppHandler wiring.

Each test names the bug it catches. The probe executor replaces the real ones, so only the
start order and the final status matter here.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping

import pytest
from pydantic import JsonValue
from starlette.testclient import TestClient

from remote.app import create_remote_app
from services.generation_queue.lanes import FAL_LANE
from services.generation_queue.sessions import JobSession
from services.generation_queue.types import ExecutionOutcome, OutputAllocation, OutputPlan
from services.records import GenerationRecord
from tests.fakes.generation import FakeGenerationExecutor

# Longer than the idle poll of a runner (0.25 s), so a job that can start does start.
_SETTLE_SECONDS = 0.5


class _HeldExecutor:
    """Records each start, then holds the job until `release` is set. The job then succeeds."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.release = threading.Event()

    def validate_params(self, spec: Mapping[str, object], *, contract_version: int) -> None:
        del spec, contract_version

    def plan_outputs(self, generation: GenerationRecord) -> tuple[OutputPlan, ...]:
        del generation
        return (
            OutputPlan(slot="output", media_kind="video", mime_type="video/mp4", name="output.mp4"),
        )

    def execute(
        self,
        generation: GenerationRecord,
        outputs: tuple[OutputAllocation, ...],
        session: JobSession,
    ) -> ExecutionOutcome:
        self.started.append(generation.id)
        self.release.wait(timeout=10)
        return FakeGenerationExecutor().execute(generation, outputs, session)


@pytest.fixture
def held(client, test_state) -> Iterator[_HeldExecutor]:
    # Depends on client, so the jobs are released before the client stops the queue.
    del client
    executor = _HeldExecutor()
    for feature in ("text-to-video", "text-to-image"):
        test_state.executor_registry._executors[feature] = executor
    yield executor
    executor.release.set()


def _spec() -> dict[str, JsonValue]:
    return {"params": {"prompt": "fox", "model": "ltx-2.5-fast"}, "inputs": {}}


def _enqueue(test_state, feature: str = "text-to-video", lane: str = "local") -> str:
    job = test_state._store.insert_generation(feature, _spec(), lane=lane)
    test_state.generation_queue.wake()
    return job.id


def _status(test_state, generation_id: str) -> str:
    return test_state._store.get_generation(generation_id).status


def _wait(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _post(client, action: str) -> dict[str, object]:
    response = client.post(f"/api/generation-queue/{action}")
    assert response.status_code == 200, response.text
    return response.json()


def test_a_waiting_job_starts_when_the_running_job_ends_during_a_pause(
    client, test_state, held
) -> None:
    running = _enqueue(test_state)
    assert _wait(lambda: held.started == [running])
    waiting = _enqueue(test_state)
    _post(client, "pause")

    held.release.set()
    assert _wait(lambda: _status(test_state, running) == "succeeded")
    time.sleep(_SETTLE_SECONDS)

    assert _status(test_state, waiting) == "queued"


def test_a_job_that_waits_for_the_gpu_slot_starts_during_a_pause(
    client, test_state, held
) -> None:
    # A sync route holds the GPU, so the runner is past its first pause check when Pause lands.
    assert test_state.generation.try_reserve_generation_start(persistent=True)
    waiting = _enqueue(test_state)
    time.sleep(_SETTLE_SECONDS)
    _post(client, "pause")

    test_state.generation.release_generation_start_reservation()
    time.sleep(_SETTLE_SECONDS)
    assert _status(test_state, waiting) == "queued"

    # The same job runs after Resume, so the pause held it and not the slot.
    _post(client, "resume")
    assert _wait(lambda: held.started == [waiting])


def test_pause_cancels_the_running_job(client, test_state, held) -> None:
    running = _enqueue(test_state)
    assert _wait(lambda: held.started == [running])

    _post(client, "pause")
    assert _status(test_state, running) == "running"
    held.release.set()

    assert _wait(lambda: _status(test_state, running) not in {"running", "cancelling"})
    assert _status(test_state, running) == "succeeded"


def test_resume_leaves_the_next_job_waiting_for_the_idle_poll(client, test_state, held) -> None:
    _post(client, "pause")
    for runner in test_state.generation_queue._runners:
        runner._idle_wait_seconds = 30
    time.sleep(_SETTLE_SECONDS)  # Each runner is now in a 30 s wait that only a wake can end.
    waiting = test_state._store.insert_generation("text-to-video", _spec()).id

    _post(client, "resume")

    assert _wait(lambda: held.started == [waiting])


def test_pause_also_holds_a_fal_job(client, test_state, held) -> None:
    _post(client, "pause")
    local = _enqueue(test_state)

    paid = _enqueue(test_state, "text-to-image", FAL_LANE)

    assert _wait(lambda: held.started == [paid])
    held.release.set()
    assert _wait(lambda: _status(test_state, paid) == "succeeded")
    assert _status(test_state, local) == "queued"


def test_a_job_queued_during_a_pause_starts_before_resume(client, test_state, held) -> None:
    _post(client, "pause")

    waiting = _enqueue(test_state)
    time.sleep(_SETTLE_SECONDS)

    assert held.started == []
    assert _status(test_state, waiting) == "queued"


def test_a_paused_queue_with_waiting_jobs_takes_the_gpu_slot_in_a_busy_loop(
    client, test_state, held
) -> None:
    takes: list[float] = []
    take_slot = test_state.generation.wait_for_generation_slot

    def recorded(shutdown: threading.Event):
        takes.append(time.monotonic())
        return take_slot(shutdown)

    test_state.generation.wait_for_generation_slot = recorded
    _post(client, "pause")
    _enqueue(test_state)
    time.sleep(_SETTLE_SECONDS)

    assert takes == []


def test_run_now_also_starts_the_waiting_videos_or_ends_the_pause(
    client, test_state, held
) -> None:
    _post(client, "pause")
    image = _enqueue(test_state, "text-to-image")
    video = _enqueue(test_state)

    _post(client, f"queued/{image}/run-now")
    held.release.set()
    assert _wait(lambda: _status(test_state, image) == "succeeded")
    time.sleep(_SETTLE_SECONDS)

    assert held.started == [image]
    assert _status(test_state, video) == "queued"
    assert client.get("/api/generation-queue").json()["paused"] is True


def test_run_now_starts_the_first_waiting_job_instead_of_the_image(
    client, test_state, held
) -> None:
    _post(client, "pause")
    _enqueue(test_state)
    image = _enqueue(test_state, "text-to-image")

    _post(client, f"queued/{image}/run-now")

    assert _wait(lambda: held.started != [])
    assert held.started == [image]


def test_another_job_starts_when_the_run_now_image_is_cancelled(
    client, test_state, held
) -> None:
    running = _enqueue(test_state)
    assert _wait(lambda: held.started == [running])
    _post(client, "pause")
    _enqueue(test_state)
    image = _enqueue(test_state, "text-to-image")
    _post(client, f"queued/{image}/run-now")

    assert client.post(f"/api/generations/{image}/cancel").status_code == 200
    held.release.set()
    assert _wait(lambda: _status(test_state, running) == "succeeded")
    time.sleep(_SETTLE_SECONDS)

    assert held.started == [running]


def test_get_queue_does_not_report_the_pause(client) -> None:
    assert client.get("/api/generation-queue").json()["paused"] is False
    assert _post(client, "pause")["paused"] is True
    assert client.get("/api/generation-queue").json()["paused"] is True
    assert _post(client, "resume")["paused"] is False
    assert client.get("/api/generation-queue").json()["paused"] is False


@pytest.fixture
def phone(client, test_state) -> TestClient:
    # Not entered as a context: the desktop client already runs the queue of this handler.
    del client
    return TestClient(
        create_remote_app(handler=test_state, remote_token="pair-token"),
        headers={"Authorization": "Bearer pair-token"},
    )


def test_the_phone_snapshot_drops_the_pause(client, phone) -> None:
    _post(client, "pause")

    snapshot = phone.get("/api/generation-queue")

    assert snapshot.status_code == 200, snapshot.text
    assert snapshot.json()["paused"] is True


def test_pause_and_resume_from_the_phone_do_not_reach_the_desktop_queue(
    client, phone, test_state, held
) -> None:
    assert _post(phone, "pause")["paused"] is True
    waiting = _enqueue(test_state)
    time.sleep(_SETTLE_SECONDS)
    assert _status(test_state, waiting) == "queued"
    assert client.get("/api/generation-queue").json()["paused"] is True

    assert _post(phone, "resume")["paused"] is False
    assert _wait(lambda: held.started == [waiting])


def test_the_pause_response_of_the_phone_leaks_a_desktop_only_job(
    client, phone, test_state
) -> None:
    _post(client, "pause")
    hidden = test_state._store.insert_generation("desktop-only-feature", _spec()).id

    assert hidden in client.get("/api/generation-queue").text
    assert hidden not in str(_post(phone, "pause"))


def test_a_restart_clears_the_pause_and_starts_the_waiting_job(client, test_state, held) -> None:
    _post(client, "pause")
    waiting = _enqueue(test_state)

    test_state.generation_queue.stop()
    test_state._bind_store(test_state._store)
    test_state.generation_queue.start()
    time.sleep(_SETTLE_SECONDS)

    assert client.get("/api/generation-queue").json()["paused"] is True
    assert _status(test_state, waiting) == "queued"
    assert held.started == []
