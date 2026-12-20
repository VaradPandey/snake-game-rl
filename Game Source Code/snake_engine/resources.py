"""Typed global resource registry (inspired by Bevy Resources and Nystrom's Service Locator)."""

from __future__ import annotations

from typing import TypeVar

R = TypeVar("R")


class ResourceRegistry:
    """Holds singleton-per-type engine/game resources without global module state."""

    def __init__(self) -> None:
        self._resources: dict[type[object], object] = {}

    def insert(self, resource: object, key_type: type[object] | None = None) -> None:
        """Register or replace a resource keyed by its concrete type or explicit interface type."""
        key = key_type if key_type is not None else type(resource)
        self._resources[key] = resource

    def get(self, resource_type: type[R]) -> R | None:
        """Return the registered resource for resource_type, or None."""
        return self._resources.get(resource_type)  # type: ignore[return-value]

    def require(self, resource_type: type[R]) -> R:
        """Return the registered resource for resource_type or raise KeyError."""
        res = self.get(resource_type)
        if res is None:
            raise KeyError(f"Resource {resource_type.__name__} is not registered.")
        return res

    def contains(self, resource_type: type[object]) -> bool:
        """Return True if resource_type is present."""
        return resource_type in self._resources
