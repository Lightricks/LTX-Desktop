"""The pause of the generation queue, kept across restarts.

The user sets it, so only the user clears it: a restart or a backend crash must not start the
jobs that wait. It has its own file, because Electron rewrites app_state.json from its own copy
and a write from the backend could be lost.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from pydantic import BaseModel

logger = logging.getLogger(__name__)

QUEUE_STATE_FILENAME = "queue_state.json"


class _StoredQueueState(BaseModel):
    paused: bool = False


class QueuePause:
    def __init__(self, path: Path | None = None) -> None:
        """Without a path the pause is in memory only."""
        self._path = path
        self._paused = threading.Event()
        # One change at a time, so the file never ends with the older of two changes.
        self._lock = threading.Lock()
        # Jobs the user starts during the pause. Not saved: a restart must start nothing.
        self._run_now: frozenset[str] = frozenset()
        if self._read():
            self._paused.set()

    def is_paused(self) -> bool:
        return self._paused.is_set()

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            if paused:
                self._paused.set()
            else:
                self._paused.clear()
                self._run_now = frozenset()
            self._write(paused)

    def startable_ids(self) -> frozenset[str] | None:
        """The only queued jobs that can start now. None when the queue is not paused."""
        return self._run_now if self.is_paused() else None

    def run_now(self, generation_id: str) -> None:
        with self._lock:
            # Without a pause the job starts in its turn. A later pause must hold it.
            if self.is_paused():
                self._run_now |= {generation_id}

    def withdraw_run_now(self, generation_id: str) -> None:
        with self._lock:
            self._run_now -= {generation_id}

    def _read(self) -> bool:
        if self._path is None:
            return False
        try:
            raw = self._path.read_text(encoding="utf-8")
            return _StoredQueueState.model_validate_json(raw).paused
        except FileNotFoundError:
            return False
        except (OSError, ValueError):
            logger.warning("Could not read %s", self._path.name, exc_info=True)
            return False

    def _write(self, paused: bool) -> None:
        """Best effort. When it fails, the pause still applies until the app stops."""
        if self._path is None:
            return
        temporary = self._path.with_name(f"{self._path.name}.tmp")
        try:
            temporary.write_text(
                _StoredQueueState(paused=paused).model_dump_json(), encoding="utf-8"
            )
            os.replace(temporary, self._path)
        except OSError:
            logger.warning("Could not save %s", self._path.name, exc_info=True)
