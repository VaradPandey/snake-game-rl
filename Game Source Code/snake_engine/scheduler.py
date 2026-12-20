"""Phase-ordered App scheduler and Plugin architecture (inspired by Bevy and Flecs)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol

from snake_engine.ecs import World
from snake_engine.events import EventBus
from snake_engine.resources import ResourceRegistry


class Phase(Enum):
    """Deterministic execution stages in the application lifecycle."""

    STARTUP = auto()
    INPUT = auto()
    PRE_UPDATE = auto()
    FIXED_UPDATE = auto()
    POST_UPDATE = auto()
    RENDER = auto()
    SHUTDOWN = auto()


SystemFn = Callable[["App"], None]


@dataclass(frozen=True, slots=True)
class _RegisteredSystem:
    priority: int
    order: int
    fn: SystemFn


class Plugin(Protocol):
    """Encapsulates a cohesive, decoupled engine or gameplay feature module."""

    def build(self, app: App) -> None:
        """Register resources, entities, event handlers, and systems onto the app."""
        ...


class App:
    """Central coordinator owning World, Resources, EventBus, and phased Systems."""

    def __init__(self) -> None:
        self.world = World()
        self.resources = ResourceRegistry()
        self.events = EventBus()
        self.running: bool = True
        self._started: bool = False
        self._system_counter: int = 0
        self._systems: dict[Phase, list[_RegisteredSystem]] = {phase: [] for phase in Phase}
        self._plugins: list[Plugin] = []

    def add_plugin(self, plugin: Plugin) -> App:
        """Register and build a plugin on this app."""
        self._plugins.append(plugin)
        plugin.build(self)
        return self

    def add_system(self, phase: Phase, fn: SystemFn, *, priority: int = 0) -> App:
        """Register a system function to execute in the specified phase (lower priority runs first)."""
        self._system_counter += 1
        entries = self._systems[phase]
        entries.append(_RegisteredSystem(priority=priority, order=self._system_counter, fn=fn))
        entries.sort(key=lambda item: (item.priority, item.order))
        return self

    def run_phase(self, phase: Phase) -> None:
        """Execute all systems registered under the given phase in priority order."""
        for entry in self._systems[phase]:
            entry.fn(self)
        self.events.flush()

    def startup(self) -> None:
        """Run STARTUP systems once before the main loop begins."""
        if not self._started:
            self._started = True
            self.run_phase(Phase.STARTUP)

    def shutdown(self) -> None:
        """Run SHUTDOWN systems cleanly on exit."""
        self.running = False
        self.run_phase(Phase.SHUTDOWN)

    def stop(self) -> None:
        """Signal the main loop to exit after the current frame."""
        self.running = False
