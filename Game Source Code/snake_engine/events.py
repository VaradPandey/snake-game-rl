"""Typed Event Bus supporting immediate subscribers and queued frame events."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import TypeVar

E = TypeVar("E")
Handler = Callable[[object], None]


class EventBus:
    """Decouples event producers from consumers across subsystems and time."""

    def __init__(self) -> None:
        self._subscribers: dict[type[object], list[Handler]] = {}
        self._queue: deque[object] = deque()

    def subscribe(self, event_type: type[E], handler: Callable[[E], None]) -> None:
        """Register a callback invoked whenever event_type is dispatched."""
        handlers = self._subscribers.setdefault(event_type, [])
        handlers.append(handler)  # type: ignore[arg-type]

    def unsubscribe(self, event_type: type[E], handler: Callable[[E], None]) -> None:
        """Remove a previously registered callback if present."""
        handlers = self._subscribers.get(event_type)
        if handlers and handler in handlers:
            handlers.remove(handler)  # type: ignore[arg-type]

    def emit(self, event: object) -> None:
        """Enqueue an event to be dispatched during the next flush."""
        self._queue.append(event)

    def emit_now(self, event: object) -> None:
        """Synchronously dispatch an event to all subscribers of its exact type."""
        for handler in list(self._subscribers.get(type(event), ())):
            handler(event)

    def flush(self) -> list[object]:
        """Dispatch all queued events in FIFO order and return the dispatched list."""
        dispatched: list[object] = []
        while self._queue:
            event = self._queue.popleft()
            dispatched.append(event)
            self.emit_now(event)
        return dispatched

    def clear(self) -> None:
        """Drop all pending queued events."""
        self._queue.clear()
