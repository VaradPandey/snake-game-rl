"""Inference-only loop-breaker wrapper for trained MaskablePPO Snake agents."""

from __future__ import annotations

from collections import Counter
from typing import Any, Literal

import numpy as np

LoopBreakerStrategy = Literal["none", "stochastic", "food_bfs"]


def normalize_strategy(strategy: str) -> LoopBreakerStrategy:
    val = strategy.strip().lower()
    if val in ("food_bfs", "food_bfs_tiebreak"):
        return "food_bfs"
    if val in ("none", "stochastic"):
        return val  # type: ignore[return-value]
    raise ValueError(f"Unsupported loop-breaker strategy={strategy!r}; expected none, stochastic, or food_bfs.")


class InferenceLoopBreaker:
    """Detects exact state repeats or food-stagnation loops and overrides greedy actions."""

    def __init__(
        self,
        strategy: str = "none",
        stagnation_multiplier: float = 2.0,
        repeat_threshold: int = 2,
    ) -> None:
        self.strategy: LoopBreakerStrategy = normalize_strategy(strategy)
        self.stagnation_multiplier = stagnation_multiplier
        self.repeat_threshold = repeat_threshold
        self.visit_counts: Counter[tuple[Any, ...]] = Counter()
        self.last_score: int = 0
        self.ticks_since_last_apple: int = 0
        self.triggers_fired: int = 0

    def reset(self) -> None:
        """Reset per-episode counters."""
        self.visit_counts.clear()
        self.last_score = 0
        self.ticks_since_last_apple = 0
        self.triggers_fired = 0

    def _state_key(self, env: Any) -> tuple[Any, ...]:
        snake = env._get_snake()
        food = env._get_food()
        food_pos = food.position if food is not None else None
        return (snake.head, snake.direction, food_pos, tuple(snake.segments))

    def select_action(
        self,
        model: Any,
        env: Any,
        obs: np.ndarray | dict[str, np.ndarray],
        action_mask: np.ndarray | None = None,
    ) -> int:
        """Select next action, applying loop-breaker fallback when a cycle/stagnation triggers."""
        mask = action_mask if action_mask is not None else env.action_masks()

        if self.strategy == "none":
            if action_mask is not None or hasattr(env, "action_masks"):
                action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            else:
                action, _ = model.predict(obs, deterministic=True)
            return int(action)

        snake = env._get_snake()
        key = self._state_key(env)
        self.visit_counts[key] += 1

        is_repeat = self.visit_counts[key] >= self.repeat_threshold
        is_stagnant = self.ticks_since_last_apple >= int(self.stagnation_multiplier * snake.length)
        triggered = (is_repeat or is_stagnant) and int(np.sum(mask)) > 1

        if not triggered:
            action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            return int(action)

        self.triggers_fired += 1
        if self.strategy == "stochastic":
            action, _ = model.predict(obs, deterministic=False, action_masks=mask)
            return int(action)

        # Strategy B: food_bfs_tiebreak among legal (mask == True) actions.
        vec = obs["vec"] if isinstance(obs, dict) else obs
        if len(vec) >= 41:
            legal = [i for i in range(3) if bool(mask[i])]
            dists = [float(vec[38 + i]) for i in legal]
            min_dist = min(dists)
            if min_dist < 1.0 - 1e-6:
                best = [i for i, d in zip(legal, dists) if abs(d - min_dist) <= 1e-7]
                if len(best) == 1:
                    return int(best[0])

        action, _ = model.predict(obs, deterministic=False, action_masks=mask)
        return int(action)

    def observe_step(self, info: dict[str, Any]) -> None:
        """Update stagnation counters after env.step(); resets history whenever score rises."""
        score = int(info.get("score", self.last_score))
        if score > self.last_score:
            self.last_score = score
            self.ticks_since_last_apple = 0
            self.visit_counts.clear()
        else:
            self.ticks_since_last_apple += 1
