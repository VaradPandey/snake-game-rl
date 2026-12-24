"""Runtime AI controller integrating NumpyPolicyBank with Snake simulation state."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from snake_game.ai.features import SnakeFeatureExtractor, resolve_relative_direction
from snake_game.ai.modes import ControlModeSpec, get_control_mode
from snake_game.ai.numpy_policy import NumpyPolicyBank
from snake_game.domain.components import FoodItem, GameSessionState, GridBounds, SnakeBody
from snake_game.domain.types import Direction, GameAction

_DIRECTION_TO_ACTION: dict[Direction, GameAction] = {
    Direction.UP: GameAction.MOVE_UP,
    Direction.DOWN: GameAction.MOVE_DOWN,
    Direction.LEFT: GameAction.MOVE_LEFT,
    Direction.RIGHT: GameAction.MOVE_RIGHT,
}


class SnakeAiController:
    """Chooses the next movement GameAction for any selected Human/AI mode."""

    def __init__(
        self,
        models_path: Path,
        initial_mode_id: str = "human",
        seed: int | None = None,
    ) -> None:
        self._models_path = Path(models_path)
        self._policy_bank: NumpyPolicyBank | None = None
        self._extractor = SnakeFeatureExtractor()
        self._mode: ControlModeSpec = get_control_mode(initial_mode_id)
        self._rng = np.random.default_rng(seed)

        # Inference loop-breaker state (active in v4_1_lb).
        self._visit_counts: Counter[tuple[Any, ...]] = Counter()
        self._last_score: int = 0
        self._ticks_since_last_apple: int = 0
        self.loop_triggers_fired: int = 0

    @property
    def mode(self) -> ControlModeSpec:
        return self._mode

    @property
    def is_ai_active(self) -> bool:
        return self._mode.is_ai

    def ensure_loaded(self) -> NumpyPolicyBank:
        """Lazily load compressed .npz policy bank on first AI use."""
        if self._policy_bank is None:
            self._policy_bank = NumpyPolicyBank(self._models_path)
        return self._policy_bank

    def reset_episode(self) -> None:
        """Clear loop-breaker visit table and stagnation counters."""
        self._visit_counts.clear()
        self._last_score = 0
        self._ticks_since_last_apple = 0
        self.loop_triggers_fired = 0

    def set_mode(self, mode_id: str) -> ControlModeSpec:
        """Switch active control mode and reset episode tracking."""
        spec = get_control_mode(mode_id)
        if spec.is_ai:
            self.ensure_loaded()
        self._mode = spec
        self.reset_episode()
        return spec

    def observe_post_step(self, session: GameSessionState) -> None:
        """Advance loop-breaker counters after a simulation tick completes."""
        if session.score > self._last_score:
            self._last_score = session.score
            self._ticks_since_last_apple = 0
            self._visit_counts.clear()
        else:
            self._ticks_since_last_apple += 1

    def decide_action(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
    ) -> GameAction | None:
        """Compute the next directional GameAction for the active AI policy (None in Human mode)."""
        spec = self._mode
        if not spec.is_ai or spec.model_key is None:
            return None

        bank = self.ensure_loaded()
        obs, mask = self._extractor.build_observation_and_mask(spec, bounds, snake, food)

        deterministic = True
        if spec.loop_breaker:
            food_pos = food.position if food is not None else None
            state_key = (snake.head, snake.direction, food_pos, tuple(snake.segments))
            self._visit_counts[state_key] += 1
            is_repeat = self._visit_counts[state_key] >= 2
            is_stagnant = self._ticks_since_last_apple >= int(2.0 * snake.length)
            if (is_repeat or is_stagnant) and int(np.sum(mask)) > 1:
                deterministic = False
                self.loop_triggers_fired += 1

        rel_action = bank.predict(
            spec.model_key,
            obs,
            action_mask=mask,
            deterministic=deterministic,
            rng=self._rng,
        )
        target_dir = resolve_relative_direction(snake.direction, rel_action)
        return _DIRECTION_TO_ACTION[target_dir]
