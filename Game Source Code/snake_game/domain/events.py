"""Typed domain events emitted by the simulation and consumed by outer adapters."""

from __future__ import annotations

from dataclasses import dataclass

from snake_game.domain.types import DeathReason, GridPos


@dataclass(frozen=True, slots=True)
class SnakeMovedEvent:
    head: GridPos
    ate_apple: bool


@dataclass(frozen=True, slots=True)
class AppleEatenEvent:
    position: GridPos
    new_score: int
    new_length: int


@dataclass(frozen=True, slots=True)
class AppleSpawnedEvent:
    position: GridPos


@dataclass(frozen=True, slots=True)
class ScoreChangedEvent:
    score: int
    high_score: int


@dataclass(frozen=True, slots=True)
class HighScoreUpdatedEvent:
    high_score: int


@dataclass(frozen=True, slots=True)
class GameOverEvent:
    reason: DeathReason
    final_score: int
    high_score: int
    won: bool = False


@dataclass(frozen=True, slots=True)
class GameRestartedEvent:
    high_score: int
