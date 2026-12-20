"""Pure data components and simulation resources (zero logic, zero rendering dependencies)."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

from snake_game.domain.types import DeathReason, Direction, GamePhase, GridPos


@dataclass(slots=True)
class GridBounds:
    """Playable grid dimensions."""

    width: int
    height: int


@dataclass(slots=True)
class SnakeBody:
    """Ordered snake segments from head (index 0) to tail (index -1)."""

    segments: deque[GridPos]
    direction: Direction
    pending_growth: int = 0

    @property
    def head(self) -> GridPos:
        return self.segments[0]

    @property
    def tail(self) -> GridPos:
        return self.segments[-1]

    @property
    def length(self) -> int:
        return len(self.segments)


@dataclass(slots=True)
class TurnBuffer:
    """Bounded directional input buffer preventing dropped fast turns and 180-degree reversals."""

    pending: deque[Direction] = field(default_factory=deque)
    max_buffered: int = 2


@dataclass(slots=True)
class FoodItem:
    """Position of an active apple on the grid."""

    position: GridPos


@dataclass(slots=True)
class GameSessionState:
    """Global mutable session state tracked as an engine resource."""

    phase: GamePhase = GamePhase.READY
    score: int = 0
    high_score: int = 0
    death_reason: DeathReason = DeathReason.NONE
    ticks: int = 0


@dataclass(slots=True)
class RngResource:
    """Seedable PRNG wrapper ensuring deterministic simulation when seeded."""

    rng: random.Random = field(default_factory=random.Random)
