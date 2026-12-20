"""Minimal Entity-Component registry (inspired by EnTT sparse pools and Esper)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TypeVar

EntityId = int
C = TypeVar("C")
C1 = TypeVar("C1")
C2 = TypeVar("C2")


class World:
    """Stores entities as integer IDs and components grouped by component type."""

    def __init__(self) -> None:
        self._next_id: int = 1
        self._alive: set[EntityId] = set()
        self._pools: dict[type[object], dict[EntityId, object]] = {}

    def spawn(self, *components: object) -> EntityId:
        """Create a new entity and attach any initial components."""
        entity_id = self._next_id
        self._next_id += 1
        self._alive.add(entity_id)
        for component in components:
            self.add_component(entity_id, component)
        return entity_id

    def despawn(self, entity_id: EntityId) -> None:
        """Remove an entity and all of its attached components."""
        self._alive.discard(entity_id)
        for pool in self._pools.values():
            pool.pop(entity_id, None)

    def clear(self) -> None:
        """Remove all entities and components from the world."""
        self._alive.clear()
        self._pools.clear()

    def is_alive(self, entity_id: EntityId) -> bool:
        """Return True if the entity exists in the world."""
        return entity_id in self._alive

    def add_component(self, entity_id: EntityId, component: object) -> None:
        """Attach or replace a component on an existing entity."""
        if entity_id not in self._alive:
            raise KeyError(f"Entity {entity_id} does not exist.")
        pool = self._pools.setdefault(type(component), {})
        pool[entity_id] = component

    def remove_component(self, entity_id: EntityId, component_type: type[C]) -> None:
        """Detach a component type from an entity if present."""
        pool = self._pools.get(component_type)
        if pool is not None:
            pool.pop(entity_id, None)

    def get_component(self, entity_id: EntityId, component_type: type[C]) -> C | None:
        """Retrieve a component attached to a specific entity, or None."""
        pool = self._pools.get(component_type)
        if pool is None:
            return None
        return pool.get(entity_id)  # type: ignore[return-value]

    def require_component(self, entity_id: EntityId, component_type: type[C]) -> C:
        """Retrieve a component attached to an entity or raise KeyError."""
        comp = self.get_component(entity_id, component_type)
        if comp is None:
            raise KeyError(
                f"Entity {entity_id} missing required component {component_type.__name__}"
            )
        return comp

    def query_one(self, component_type: type[C]) -> Iterator[tuple[EntityId, C]]:
        """Yield (entity_id, component) pairs for all entities with component_type."""
        pool = self._pools.get(component_type)
        if not pool:
            return
        for entity_id, component in list(pool.items()):
            if entity_id in self._alive:
                yield entity_id, component  # type: ignore[misc]

    def query(self, *component_types: type[object]) -> Iterator[tuple[EntityId, tuple[object, ...]]]:
        """Yield (entity_id, (comp1, comp2, ...)) for entities having all requested components."""
        if not component_types:
            return
        pools = [self._pools.get(ctype) for ctype in component_types]
        if any(pool is None or not pool for pool in pools):
            return
        # Iterate over the smallest pool for efficiency (EnTT-style intersection).
        non_empty = [pool for pool in pools if pool is not None]
        smallest = min(non_empty, key=len)
        for entity_id in list(smallest.keys()):
            if entity_id not in self._alive:
                continue
            if all(entity_id in pool for pool in non_empty):
                yield entity_id, tuple(pool[entity_id] for pool in non_empty)
