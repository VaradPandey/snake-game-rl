"""Unit tests for RL/loop_breaker.py."""

from __future__ import annotations

import numpy as np

from loop_breaker import InferenceLoopBreaker
from snake_env import SnakeEnv
from snake_game.config import GameConfig, GridConfig
from snake_game.domain import Direction, GridPos


class _StubModel:
    def __init__(self, det_action: int = 0, stoch_action: int = 2) -> None:
        self.det_action = det_action
        self.stoch_action = stoch_action
        self.calls: list[tuple[bool, list[bool]]] = []

    def predict(self, obs, deterministic: bool = True, action_masks=None):
        self.calls.append((bool(deterministic), list(action_masks) if action_masks is not None else []))
        return (self.det_action if deterministic else self.stoch_action), None


def test_loop_breaker_state_repeat_and_food_bfs_tiebreak() -> None:
    env = SnakeEnv(
        render_mode=None,
        config=GameConfig(grid=GridConfig(8, 8, 3), seed=1),
        use_tail_bfs=True,
        use_food_bfs=True,
    )
    try:
        obs, info = env.reset(seed=1)
        mask = np.array([True, True, False], dtype=bool)

        # Craft obs[38:41] where action 2 is lowest (0.05) BUT masked False,
        # action 1 is lowest LEGAL (0.10), and action 0 is higher (0.50).
        obs_test = obs.copy()
        obs_test[38:41] = [0.50, 0.10, 0.05]

        model = _StubModel(det_action=0, stoch_action=0)
        breaker = InferenceLoopBreaker(strategy="food_bfs", stagnation_multiplier=10.0, repeat_threshold=2)
        breaker.reset()

        # First visit -> no trigger -> greedy deterministic (0)
        a1 = breaker.select_action(model, env, obs_test, action_mask=mask)
        assert a1 == 0 and breaker.triggers_fired == 0

        # Exact same state seen a second time without score change -> trigger fires!
        # Must pick action 1 (legal min food_bfs = 0.10), ignoring masked action 2 (0.05).
        a2 = breaker.select_action(model, env, obs_test, action_mask=mask)
        assert a2 == 1 and breaker.triggers_fired == 1

        # Score increases -> visit history resets so next step returns to greedy (0).
        breaker.observe_step({"score": 1})
        a3 = breaker.select_action(model, env, obs_test, action_mask=mask)
        assert a3 == 0 and breaker.triggers_fired == 1

        # Stagnation trigger after 2 * snake_length steps & tied food_bfs falls back to stochastic (deterministic=False).
        breaker_s = InferenceLoopBreaker(strategy="food_bfs", stagnation_multiplier=2.0, repeat_threshold=99)
        breaker_s.reset()
        snake = env._get_snake()
        snake.direction = Direction.RIGHT
        snake.segments.clear()
        snake.segments.extend([GridPos(4, 4), GridPos(3, 4), GridPos(2, 4)])
        breaker_s.ticks_since_last_apple = 2 * 3  # == 6

        obs_tied = obs.copy()
        obs_tied[38:41] = [0.25, 0.25, 0.80]
        model_tied = _StubModel(det_action=0, stoch_action=1)
        a4 = breaker_s.select_action(model_tied, env, obs_tied, action_mask=np.array([True, True, True], dtype=bool))
        assert a4 == 1 and model_tied.calls[-1][0] is False and breaker_s.triggers_fired == 1
    finally:
        env.close()


def test_loop_breaker_stochastic_mode_and_single_legal_action() -> None:
    env = SnakeEnv(render_mode=None, config=GameConfig(grid=GridConfig(8, 8, 3), seed=2), use_tail_bfs=True, use_food_bfs=True)
    try:
        obs, _ = env.reset(seed=2)
        model = _StubModel(det_action=0, stoch_action=2)
        breaker = InferenceLoopBreaker(strategy="stochastic", stagnation_multiplier=2.0, repeat_threshold=2)
        breaker.reset()
        breaker.ticks_since_last_apple = 6  # >= 2 * 3

        # Only 1 legal move -> must NOT count as multi-choice trigger (uses deterministic safe move).
        a_single = breaker.select_action(model, env, obs, action_mask=np.array([True, False, False], dtype=bool))
        assert a_single == 0 and breaker.triggers_fired == 0 and model.calls[-1][0] is True

        # >1 legal moves -> fires stochastic (deterministic=False).
        a_multi = breaker.select_action(model, env, obs, action_mask=np.array([True, False, True], dtype=bool))
        assert a_multi == 2 and breaker.triggers_fired == 1 and model.calls[-1][0] is False
    finally:
        env.close()
