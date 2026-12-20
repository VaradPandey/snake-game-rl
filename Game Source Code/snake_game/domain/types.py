"""Core value objects and enums for the Snake simulation domain."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


@dataclass(frozen=True, slots=True)
class GridPos:
    """Discrete integer coordinate on the 2D game grid."""

    x: int
    y: int

    def moved(self, direction: Direction) -> GridPos:
        """Return the adjacent position one step in direction."""
        dx, dy = direction.vector
        return GridPos(self.x + dx, self.y + dy)

    def __sub__(self, other: GridPos) -> tuple[int, int]:
        return (self.x - other.x, self.y - other.y)


class Direction(Enum):
    """Cardinal movement directions on the grid."""

    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)

    @property
    def vector(self) -> tuple[int, int]:
        return self.value

    @property
    def opposite(self) -> Direction:
        return _OPPOSITES[self]

    def is_opposite(self, other: Direction) -> bool:
        return _OPPOSITES[self] is other


_OPPOSITES: dict[Direction, Direction] = {
    Direction.UP: Direction.DOWN,
    Direction.DOWN: Direction.UP,
    Direction.LEFT: Direction.RIGHT,
    Direction.RIGHT: Direction.LEFT,
}


class GamePhase(Enum):
    """Lifecycle states of a Snake game session."""

    READY = auto()
    PLAYING = auto()
    GAME_OVER = auto()
    WON = auto()


class DeathReason(Enum):
    """Cause of snake termination."""

    NONE = auto()
    WALL_COLLISION = auto()
    SELF_COLLISION = auto()


class GameAction(Enum):
    """Logical player/agent commands decoupled from physical input hardware."""

    MOVE_UP = auto()
    MOVE_DOWN = auto()
    MOVE_LEFT = auto()
    MOVE_RIGHT = auto()
    RESTART = auto()
    QUIT = auto()

    def to_direction(self) -> Direction | None:
        return _ACTION_TO_DIRECTION.get(self)


_ACTION_TO_DIRECTION: dict[GameAction, Direction] = {
    GameAction.MOVE_UP: Direction.UP,
    GameAction.MOVE_DOWN: Direction.DOWN,
    GameAction.MOVE_LEFT: Direction.LEFT,
    GameAction.MOVE_RIGHT: Direction.RIGHT,
}
