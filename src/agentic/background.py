"""Thread-safe storage primitives for resumable background model responses."""

from __future__ import annotations

from threading import RLock

from agentic.llm import BackgroundResponse


class InMemoryBackgroundResponseStore:
    """Small process-local store suitable for examples, tests, and one-node services."""

    def __init__(self) -> None:
        """Initialize an empty response store."""
        self._responses: dict[str, BackgroundResponse] = {}
        self._lock = RLock()

    def save(self, response: BackgroundResponse) -> BackgroundResponse:
        """Insert or replace a response snapshot and return it."""
        if not response.id:
            raise ValueError("background response id is required")
        with self._lock:
            self._responses[response.id] = response
        return response

    def get(self, response_id: str) -> BackgroundResponse | None:
        """Return a response snapshot when it exists."""
        with self._lock:
            return self._responses.get(response_id)

    def snapshots(self) -> tuple[BackgroundResponse, ...]:
        """Return a stable copy of all snapshots, ordered by response id."""
        with self._lock:
            return tuple(self._responses[key] for key in sorted(self._responses))
