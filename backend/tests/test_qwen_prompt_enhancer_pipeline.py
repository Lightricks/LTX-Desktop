"""Stop during a Qwen Enhance cancels the call and shuts the server down."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest

from inference import interrupt
from services.llama_runtime import LocalEndpoint
from services.prompt_enhancer_pipeline.qwen_prompt_enhancer_pipeline import QwenPromptEnhancerPipeline


def test_stop_while_qwen_starts_cancels_and_stops_the_server() -> None:
    events: list[str] = []

    @asynccontextmanager
    async def slow_server() -> AsyncIterator[LocalEndpoint]:
        events.append("started")
        try:
            await asyncio.sleep(60)
            yield LocalEndpoint(base_url="http://127.0.0.1:1", api_key="k")
        finally:
            events.append("stopped")

    enhancer = QwenPromptEnhancerPipeline(slow_server)
    timer = threading.Timer(0.3, interrupt.request)
    timer.start()
    try:
        with pytest.raises(interrupt.GenerationCancelledError):
            enhancer.enhance_t2v("a fox", None, seed=42)
    finally:
        timer.cancel()
        interrupt.clear()
    assert events == ["started", "stopped"]
