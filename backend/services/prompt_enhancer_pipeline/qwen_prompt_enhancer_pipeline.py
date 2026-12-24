"""Local prompt enhancement on the assistant's Qwen, served by the app's llama.cpp runtime.

It builds the same turns as the Gemini enhancer, in llama-server's OpenAI chat format. The
server starts for one call, or once for every call inside ``loaded()``, then stops so video
generation gets the GPU back.
"""

from __future__ import annotations

import asyncio
import base64
import io
from collections.abc import Callable, Coroutine, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, contextmanager
from typing import Any, TypeVar

import httpx
from PIL import Image

from inference import interrupt
from server_utils.oriented_image import open_oriented_image
from services.llama_runtime import LocalEndpoint
from services.prompt_enhancement import (
    build_default_free_rewrite_system_prompt,
    build_i2v_user_prompt_text,
    build_video_user_prompt_text,
    resolve_i2v_frames,
    resolve_video_frames,
    video_role_max_output_tokens,
    with_negative_prompt_rules,
    with_user_negative_prompt,
    with_video_role_rules,
)
from services.prompt_enhancement.i2v_frames import KeyframeStill, SceneFrame, VideoRole

QWEN_ENHANCE_MODEL = "qwen3.5:9b"
# The same long edge and output cap as the other enhancers.
_IMAGE_LONG_EDGE = 896
_JPEG_QUALITY = 85
_DEFAULT_MAX_OUTPUT_TOKENS = 512
# A cold first call on a slow GPU can take a while; the server itself is already loaded.
_CALL_TIMEOUT_SECONDS = 300
# How often a wait checks for Stop.
_CANCEL_POLL_SECONDS = 0.25

_T = TypeVar("_T")


def _run_until_stopped(loop: asyncio.AbstractEventLoop, work: Coroutine[Any, Any, _T]) -> _T:
    """Run ``work`` on ``loop``; a Stop cancels it and raises ``GenerationCancelledError``."""
    task = loop.create_task(work)
    while not task.done():
        loop.run_until_complete(asyncio.wait({task}, timeout=_CANCEL_POLL_SECONDS))
        if not task.done() and interrupt.is_requested():
            task.cancel()
            loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
            raise interrupt.GenerationCancelledError()
    return task.result()


class QwenPromptEnhancerPipeline:
    """``serve`` starts llama-server with Qwen and yields its endpoint until the block ends."""

    def __init__(self, serve: Callable[[], AbstractAsyncContextManager[LocalEndpoint]]) -> None:
        self._serve = serve
        self._held: tuple[asyncio.AbstractEventLoop, LocalEndpoint] | None = None

    @contextmanager
    def loaded(self) -> Iterator[None]:
        with self._served() as held:
            self._held = held
            try:
                yield
            finally:
                self._held = None

    @contextmanager
    def _served(self) -> Iterator[tuple[asyncio.AbstractEventLoop, LocalEndpoint]]:
        if self._held is not None:
            yield self._held
            return
        # Enhance runs on a worker thread; serve() is async, so it gets a loop of its own.
        loop = asyncio.new_event_loop()
        server = self._serve()
        try:
            # A Stop while the model loads cancels serve(), which stops llama-server.
            endpoint = _run_until_stopped(loop, server.__aenter__())
            try:
                yield loop, endpoint
            finally:
                loop.run_until_complete(server.__aexit__(None, None, None))
        finally:
            loop.close()

    def enhance_t2v(
        self,
        prompt: str,
        system_prompt: str | None,
        seed: int,
        negative_prompt: str = "",
        max_output_tokens: int | None = None,
        block_repeats: bool = True,
        reply_start: str = "",
    ) -> str:
        del block_repeats  # A Gemma decoding setting; Qwen samples without an n-gram block.
        return self._chat(
            with_user_negative_prompt(prompt, negative_prompt),
            with_negative_prompt_rules(system_prompt or build_default_free_rewrite_system_prompt(), negative_prompt),
            seed,
            max_output_tokens=max_output_tokens or _DEFAULT_MAX_OUTPUT_TOKENS,
            reply_start=reply_start,
        )

    def enhance_i2v(
        self,
        prompt: str,
        image_path: str,
        system_prompt: str | None,
        seed: int,
        last_image_path: str | None = None,
        keyframes: list[KeyframeStill] | None = None,
        duration: int | None = None,
        fps: int | None = None,
        negative_prompt: str = "",
    ) -> str:
        frames = resolve_i2v_frames(image_path, last_image_path, keyframes, fps=fps)
        user_text = build_i2v_user_prompt_text(
            prompt,
            has_last=last_image_path is not None and not keyframes,
            keyframe_count=len(keyframes) if keyframes else 0,
            duration=duration,
            fps=fps,
        )
        return self._chat(
            [*_image_parts(frames), {"type": "text", "text": with_user_negative_prompt(user_text, negative_prompt)}],
            with_negative_prompt_rules(system_prompt or build_default_free_rewrite_system_prompt(), negative_prompt),
            seed,
        )

    def enhance_with_video_frames(
        self,
        prompt: str,
        frames: Sequence[SceneFrame],
        system_prompt: str | None,
        seed: int,
        role: VideoRole,
        negative_prompt: str = "",
    ) -> str:
        user_text = build_video_user_prompt_text(
            prompt, role=role, has_look_reference=any(frame.is_reference for frame in frames)
        )
        resolved_system_prompt = with_video_role_rules(
            system_prompt or build_default_free_rewrite_system_prompt(), role
        )
        return self._chat(
            [
                *_image_parts(resolve_video_frames(frames)),
                {"type": "text", "text": with_user_negative_prompt(user_text, negative_prompt)},
            ],
            with_negative_prompt_rules(resolved_system_prompt, negative_prompt),
            seed,
            max_output_tokens=video_role_max_output_tokens(role) or _DEFAULT_MAX_OUTPUT_TOKENS,
        )

    def _chat(
        self,
        user_content: str | list[dict[str, object]],
        system_prompt: str,
        seed: int,
        *,
        max_output_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS,
        reply_start: str = "",
    ) -> str:
        messages: list[dict[str, object]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        if reply_start:
            # llama-server continues a final assistant turn instead of starting a new one, and
            # its reply already begins with that turn's text.
            messages.append({"role": "assistant", "content": reply_start})
        payload: dict[str, object] = {"model": QWEN_ENHANCE_MODEL, "messages": messages, "seed": seed, "max_tokens": max_output_tokens}
        with self._served() as (loop, endpoint):
            # A Stop drops the request; leaving the block then stops llama-server.
            reply = _run_until_stopped(loop, _complete(endpoint, payload))
        reply = reply.strip()
        return reply if reply.startswith(reply_start.strip()) else reply_start + reply


async def _complete(endpoint: LocalEndpoint, payload: dict[str, object]) -> str:
    async with httpx.AsyncClient(trust_env=False, timeout=_CALL_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{endpoint.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {endpoint.api_key}"},
            json=payload,
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"] or "")


def _image_parts(frames: Sequence[tuple[str, str | None]]) -> list[dict[str, object]]:
    """Each still as a JPEG data URL, after its label when it has one."""
    parts: list[dict[str, object]] = []
    for path, label in frames:
        if label is not None:
            parts.append({"type": "text", "text": label})
        image = open_oriented_image(path).convert("RGB")
        image.thumbnail((_IMAGE_LONG_EDGE, _IMAGE_LONG_EDGE), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=_JPEG_QUALITY)
        encoded = base64.b64encode(buffer.getvalue()).decode()
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}})
    return parts
