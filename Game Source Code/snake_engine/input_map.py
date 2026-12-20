"""HID-to-Action mapping and bounded command queue (inspired by Jason Gregory's Engine Architecture)."""

from __future__ import annotations

from collections import deque
from typing import Generic, TypeVar

A = TypeVar("A")


class ActionMap(Generic[A]):
    """Translates raw hardware key/button codes into logical game actions."""

    def __init__(self, bindings: dict[int, A] | None = None) -> None:
        self._bindings: dict[int, A] = dict(bindings or {})

    def bind(self, raw_code: int, action: A) -> None:
        """Bind a physical input code to a logical action."""
        self._bindings[raw_code] = action

    def unbind(self, raw_code: int) -> None:
        """Remove a binding if present."""
        self._bindings.pop(raw_code, None)

    def resolve(self, raw_code: int) -> A | None:
        """Translate a raw physical input code to a logical action, or None."""
        return self._bindings.get(raw_code)


class CommandQueue(Generic[A]):
    """Bounded FIFO buffer capturing logical actions between simulation ticks."""

    def __init__(self, max_size: int = 8) -> None:
        self._queue: deque[A] = deque(maxlen=max_size)

    def push(self, action: A) -> None:
        """Enqueue a logical action."""
        self._queue.append(action)

    def pop_all(self) -> list[A]:
        """Drain and return all queued actions in arrival order."""
        items = list(self._queue)
        self._queue.clear()
        return items

    def clear(self) -> None:
        """Discard all pending actions."""
        self._queue.clear()

    def __len__(self) -> int:
        return len(self._queue)
