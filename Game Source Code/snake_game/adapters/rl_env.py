"""Headless, Gymnasium-style RL adapter wrapping the pure SnakeSimulationPlugin."""

from __future__ import annotations

from dataclasses import dataclass
import random

from snake_engine import App, CommandQueue, Phase
from snake_game.config import GameConfig
from snake_game.domain import (
    AppleEatenEvent,
    FoodItem,
    GameAction,
    GamePhase,
    GameSessionState,
    GridBounds,
    RngResource,
    SnakeBody,
    SnakeSimulationPlugin,
)


@dataclass(frozen=True, slots=True)
class StepResult:
    """Lightweight step observation tuple matching Gymnasium semantics."""

    observation: dict[str, object]
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, object]


_ACTION_INDEX_TO_GAME_ACTION: tuple[GameAction, ...] = (
    GameAction.MOVE_UP,
    GameAction.MOVE_DOWN,
    GameAction.MOVE_LEFT,
    GameAction.MOVE_RIGHT,
)


class HeadlessSnakeEnv:
    """Zero-window, deterministic environment ready for RL agents and fast rollouts."""

    def __init__(self, config: GameConfig | None = None) -> None:
        self._config = config or GameConfig()
        self._app = App()
        self._sim = SnakeSimulationPlugin(self._config)
        self._app.add_plugin(self._sim)
        self._ate_apple_this_step: bool = False
        self._app.events.subscribe(AppleEatenEvent, self._on_apple_eaten)
        self._app.startup()

    def _on_apple_eaten(self, _event: AppleEatenEvent) -> None:
        self._ate_apple_this_step = True

    def reset(self, seed: int | None = None) -> dict[str, object]:
        """Reset simulation state with an optional deterministic seed."""
        if seed is not None:
            self._app.resources.insert(RngResource(random.Random(seed)))
        self._sim.reset_session(self._app, emit_event=False)
        return self._build_observation()

    def step(self, action_index: int) -> StepResult:
        """Advance exactly one simulation tick using action index 0..3 (W/S/A/D)."""
        if not 0 <= action_index < len(_ACTION_INDEX_TO_GAME_ACTION):
            raise ValueError(f"Invalid action_index {action_index}; expected 0..3.")

        session = self._app.resources.require(GameSessionState)
        commands: CommandQueue[GameAction] = self._app.resources.require(CommandQueue)
        was_ready = session.phase is GamePhase.READY

        self._ate_apple_this_step = False
        commands.push(_ACTION_INDEX_TO_GAME_ACTION[action_index])
        self._app.run_phase(Phase.PRE_UPDATE)
        if not was_ready:
            self._app.run_phase(Phase.FIXED_UPDATE)

        ate_apple = self._ate_apple_this_step
        terminated = session.phase in (GamePhase.GAME_OVER, GamePhase.WON)

        reward = 0.0
        if ate_apple:
            reward = 1.0
        elif session.phase is GamePhase.GAME_OVER:
            reward = -1.0

        return StepResult(
            observation=self._build_observation(),
            reward=reward,
            terminated=terminated,
            truncated=False,
            info={
                "score": session.score,
                "ticks": session.ticks,
                "death_reason": session.death_reason,
            },
        )

    def _build_observation(self) -> dict[str, object]:
        bounds = self._app.resources.require(GridBounds)
        session = self._app.resources.require(GameSessionState)
        _, (snake,) = next(self._app.world.query(SnakeBody))
        food_iter = list(self._app.world.query_one(FoodItem))
        apple_pos = food_iter[0][1].position if food_iter else None
        assert isinstance(snake, SnakeBody)
        return {
            "grid_size": (bounds.width, bounds.height),
            "snake": [(p.x, p.y) for p in snake.segments],
            "direction": snake.direction.vector,
            "apple": (apple_pos.x, apple_pos.y) if apple_pos else None,
            "score": session.score,
            "phase": session.phase.name,
        }
