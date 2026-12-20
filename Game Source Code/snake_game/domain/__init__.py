"""Pure, engine-agnostic domain models for Snake."""

from snake_game.domain.components import (
    FoodItem,
    GameSessionState,
    GridBounds,
    RngResource,
    SnakeBody,
    TurnBuffer,
)
from snake_game.domain.events import (
    AppleEatenEvent,
    AppleSpawnedEvent,
    GameOverEvent,
    GameRestartedEvent,
    HighScoreUpdatedEvent,
    ScoreChangedEvent,
    SnakeMovedEvent,
)
from snake_game.domain.plugin import SnakeSimulationPlugin
from snake_game.domain.types import (
    DeathReason,
    Direction,
    GameAction,
    GamePhase,
    GridPos,
)

__all__ = [
    "AppleEatenEvent",
    "AppleSpawnedEvent",
    "DeathReason",
    "Direction",
    "FoodItem",
    "GameAction",
    "GameOverEvent",
    "GamePhase",
    "GameRestartedEvent",
    "GameSessionState",
    "GridBounds",
    "GridPos",
    "HighScoreUpdatedEvent",
    "RngResource",
    "ScoreChangedEvent",
    "SnakeBody",
    "SnakeMovedEvent",
    "SnakeSimulationPlugin",
    "TurnBuffer",
]
