"""High-score persistence ports, adapters, and event-driven plugin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from snake_engine import App, Phase
from snake_game.domain.components import GameSessionState
from snake_game.domain.events import HighScoreUpdatedEvent


class HighScoreStore(Protocol):
    """Port for loading and saving the persisted high score."""

    def load(self) -> int:
        ...

    def save(self, high_score: int) -> None:
        ...


class InMemoryHighScoreStore:
    """In-memory high-score store ideal for deterministic tests and headless runs."""

    def __init__(self, initial: int = 0) -> None:
        self._value = max(0, initial)

    def load(self) -> int:
        return self._value

    def save(self, high_score: int) -> None:
        self._value = max(0, high_score)


class JsonHighScoreStore:
    """Atomic-friendly JSON file store for persisting high scores across sessions."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def load(self) -> int:
        if not self._path.exists():
            return 0
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
            value = int(payload.get("high_score", 0))
            return max(0, value)
        except (OSError, ValueError, TypeError):
            return 0

    def save(self, high_score: int) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                json.dumps({"high_score": max(0, int(high_score))}, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass


class HighScorePersistencePlugin:
    """Subscribes to HighScoreUpdatedEvent and persists scores without coupling to domain."""

    def __init__(self, store: HighScoreStore) -> None:
        self._store = store

    def build(self, app: App) -> None:
        app.resources.insert(self._store, key_type=HighScoreStore)
        self._sync_loaded_high_score(app)
        app.add_system(Phase.STARTUP, self._sync_loaded_high_score, priority=5)
        app.events.subscribe(HighScoreUpdatedEvent, self._on_high_score_updated)

    def _sync_loaded_high_score(self, app: App) -> None:
        session = app.resources.get(GameSessionState)
        loaded = self._store.load()
        if session is not None and loaded > session.high_score:
            session.high_score = loaded

    def _on_high_score_updated(self, event: HighScoreUpdatedEvent) -> None:
        self._store.save(event.high_score)
