"""Gymnasium environment wrapper around the decoupled Snake domain simulation."""

from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import random
import sys
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Resolve sibling 'Game Source Code' directory so RL works from any CWD.
_GAME_SRC_DIR = Path(__file__).resolve().parent.parent / "Game Source Code"
if str(_GAME_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_GAME_SRC_DIR))

from snake_engine import App, CommandQueue, Phase
from snake_game.config import GameConfig
from snake_game.domain import (
    AppleEatenEvent,
    Direction,
    FoodItem,
    GameAction,
    GamePhase,
    GameSessionState,
    GridBounds,
    GridPos,
    RngResource,
    SnakeBody,
    SnakeSimulationPlugin,
)
from snake_game.domain.rules import check_self_collision, is_within_bounds

_CLOCKWISE_DIRS: tuple[Direction, ...] = (
    Direction.UP,
    Direction.RIGHT,
    Direction.DOWN,
    Direction.LEFT,
)

# 8 ray directions ordered clockwise starting from UP: N, NE, E, SE, S, SW, W, NW
_RAY_DIRS: tuple[tuple[int, int], ...] = (
    (0, -1),
    (1, -1),
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
)

_CARDINAL_STEPS: tuple[tuple[int, int], ...] = (
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, 0),
)

_DIR_TO_ACTION: dict[Direction, GameAction] = {
    Direction.UP: GameAction.MOVE_UP,
    Direction.DOWN: GameAction.MOVE_DOWN,
    Direction.LEFT: GameAction.MOVE_LEFT,
    Direction.RIGHT: GameAction.MOVE_RIGHT,
}


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Configurable reward shaping and starvation limits for SnakeEnv."""

    eat_apple: float = 10.0
    collision: float = -10.0
    closer: float = 0.1
    farther: float = -0.1
    starvation: float = -5.0
    starvation_multiplier: int = 100


class SnakeEnv(gym.Env[np.ndarray, int]):
    """Gymnasium Env for the classic Snake simulation using relative actions and 35-dim state."""

    metadata: dict[str, Any] = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": int(GameConfig().timing.ticks_per_second),
    }

    def __init__(
        self,
        render_mode: str | None = None,
        config: GameConfig | None = None,
        reward_config: RewardConfig | None = None,
        use_tail_bfs: bool = False,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"Unsupported render_mode={render_mode!r}; expected one of {self.metadata['render_modes']} or None."
            )

        self.render_mode = render_mode
        self.config = config or GameConfig()
        self.reward_config = reward_config or RewardConfig()
        self.use_tail_bfs = use_tail_bfs
        self.metadata = {
            "render_modes": ["human", "rgb_array"],
            "render_fps": max(1, int(round(self.config.timing.ticks_per_second))),
        }

        # Relative actions: 0 = straight, 1 = right, 2 = left
        self.action_space = spaces.Discrete(3)
        # 35-dim (v2) or 38-dim (v3) float32 vector in [0.0, 1.0]:
        #   [0..23]  : 8-direction raycasts x 3 (1/wall_dist, 1/body_dist, 1/food_dist)
        #   [24..27] : 4 one-hot direction flags (left, right, up, down)
        #   [28..31] : 4 food-relative direction flags (left, right, up, down)
        #   [32..34] : 3 BFS flood-fill reachable-space fractions (straight, right, left)
        #   [35..37] : (when use_tail_bfs=True) 3 binary tail-reachability BFS flags (straight, right, left)
        obs_dim = 38 if self.use_tail_bfs else 35
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self._app = App()
        self._sim = SnakeSimulationPlugin(self.config)
        self._app.add_plugin(self._sim)
        self._app.startup()

        self._steps_without_food: int = 0
        self._user_quit_requested: bool = False
        self._ate_apple_this_step: bool = False
        self._app.events.subscribe(AppleEatenEvent, self._on_apple_eaten)

        # Lazy-initialized pygame rendering objects (never created when render_mode is None).
        self._window: Any = None
        self._clock: Any = None
        self._renderer: Any = None

    @property
    def user_quit_requested(self) -> bool:
        """True if the user closed the pygame window or pressed Escape during rendering."""
        return self._user_quit_requested

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        # Seed the simulation PRNG from Gymnasium's np_random for reproducible rollouts.
        sim_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._app.resources.insert(RngResource(random.Random(sim_seed)))
        self._sim.reset_session(self._app, emit_event=False)

        session = self._app.resources.require(GameSessionState)
        session.phase = GamePhase.PLAYING
        self._steps_without_food = 0
        self._user_quit_requested = False

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_int = int(action)
        if not self.action_space.contains(action_int):
            raise ValueError(f"Invalid action {action!r}; expected 0, 1, or 2.")

        session = self._app.resources.require(GameSessionState)
        if session.phase in (GamePhase.GAME_OVER, GamePhase.WON):
            raise RuntimeError("step() called after episode ended; call reset() first.")

        snake = self._get_snake()
        food = self._get_food()
        prev_head = snake.head
        prev_dist = (
            abs(prev_head.x - food.position.x) + abs(prev_head.y - food.position.y)
            if food is not None
            else 0
        )

        target_dir = self._resolve_relative_direction(snake.direction, action_int)
        commands: CommandQueue[GameAction] = self._app.resources.require(CommandQueue)
        commands.push(_DIR_TO_ACTION[target_dir])

        self._ate_apple_this_step = False
        self._app.run_phase(Phase.PRE_UPDATE)
        self._app.run_phase(Phase.FIXED_UPDATE)

        ate_apple = self._ate_apple_this_step
        snake = self._get_snake()
        food = self._get_food()

        terminated = False
        truncated = False
        reward = 0.0

        if session.phase is GamePhase.GAME_OVER:
            terminated = True
            reward = self.reward_config.collision
        elif session.phase is GamePhase.WON:
            terminated = True
            reward = self.reward_config.eat_apple
        elif ate_apple:
            self._steps_without_food = 0
            reward = self.reward_config.eat_apple
        else:
            self._steps_without_food += 1
            max_starvation_steps = self.reward_config.starvation_multiplier * snake.length
            if self._steps_without_food >= max_starvation_steps:
                truncated = True
                reward = self.reward_config.starvation
            elif food is not None:
                new_dist = abs(snake.head.x - food.position.x) + abs(snake.head.y - food.position.y)
                if new_dist < prev_dist:
                    reward = self.reward_config.closer
                elif new_dist > prev_dist:
                    reward = self.reward_config.farther

        if self.render_mode == "human":
            self._render_frame()

        return self._get_obs(), float(reward), terminated, truncated, self._get_info()

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            return self._render_frame()
        if self.render_mode == "human":
            self._render_frame()
        return None

    def close(self) -> None:
        if self._window is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self._window = None
            self._clock = None
            self._renderer = None

    def _on_apple_eaten(self, _event: AppleEatenEvent) -> None:
        self._ate_apple_this_step = True

    def _resolve_relative_direction(self, current: Direction, action: int) -> Direction:
        idx = _CLOCKWISE_DIRS.index(current)
        if action == 0:
            return current
        if action == 1:
            return _CLOCKWISE_DIRS[(idx + 1) % 4]
        return _CLOCKWISE_DIRS[(idx - 1) % 4]

    def _cast_rays(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
    ) -> list[float]:
        """Cast 8-direction rays returning [1/wall_dist, 1/body_dist, 1/food_dist] per ray."""
        body_set = set(list(snake.segments)[1:])
        food_pos = food.position if food is not None else None
        head = snake.head
        features: list[float] = []

        for dx, dy in _RAY_DIRS:
            step = 1
            x = head.x + dx
            y = head.y + dy
            body_inv = 0.0
            food_inv = 0.0

            while 0 <= x < bounds.width and 0 <= y < bounds.height:
                pos = GridPos(x, y)
                if body_inv == 0.0 and pos in body_set:
                    body_inv = 1.0 / step
                if food_inv == 0.0 and food_pos is not None and pos == food_pos:
                    food_inv = 1.0 / step
                step += 1
                x += dx
                y += dy

            wall_inv = 1.0 / step
            features.extend((wall_inv, body_inv, food_inv))

        return features

    def _flood_and_tail_metrics(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
        candidate_dir: Direction,
    ) -> tuple[float, float]:
        """Compute (reachable_empty_fraction, tail_reachable_flag) via one BFS pass."""
        start = snake.head.moved(candidate_dir)
        if not is_within_bounds(start, bounds):
            return 0.0, 0.0

        will_grow = (food is not None and start == food.position) or snake.pending_growth > 0
        if check_self_collision(start, snake.segments, will_grow=will_grow):
            return 0.0, 0.0

        w = bounds.width
        h = bounds.height
        total_cells = w * h
        blocked_segments = list(snake.segments) if will_grow else list(snake.segments)[:-1]
        total_free = max(1, total_cells - len(blocked_segments))

        # Flat bytearray grid: 0 = unvisited/open, 1 = visited or blocked.
        # Tail tip is excluded from blocked_segments (walkable) unless will_grow is True.
        grid = bytearray(total_cells)
        for seg in blocked_segments:
            grid[seg.y * w + seg.x] = 1

        tail = snake.tail
        tail_idx = tail.y * w + tail.x
        start_idx = start.y * w + start.x
        reached_tail = (not will_grow) and (start_idx == tail_idx)

        grid[start_idx] = 1
        queue: deque[int] = deque((start_idx,))
        reachable = 1

        while queue:
            idx = queue.popleft()
            cy, cx = divmod(idx, w)
            if cx > 0:
                n_idx = idx - 1
                if not grid[n_idx]:
                    grid[n_idx] = 1
                    queue.append(n_idx)
                    reachable += 1
                    if n_idx == tail_idx:
                        reached_tail = True
            if cx + 1 < w:
                n_idx = idx + 1
                if not grid[n_idx]:
                    grid[n_idx] = 1
                    queue.append(n_idx)
                    reachable += 1
                    if n_idx == tail_idx:
                        reached_tail = True
            if cy > 0:
                n_idx = idx - w
                if not grid[n_idx]:
                    grid[n_idx] = 1
                    queue.append(n_idx)
                    reachable += 1
                    if n_idx == tail_idx:
                        reached_tail = True
            if cy + 1 < h:
                n_idx = idx + w
                if not grid[n_idx]:
                    grid[n_idx] = 1
                    queue.append(n_idx)
                    reachable += 1
                    if n_idx == tail_idx:
                        reached_tail = True

        return min(1.0, reachable / total_free), (1.0 if reached_tail else 0.0)

    def _get_obs(self) -> np.ndarray:
        bounds = self._app.resources.require(GridBounds)
        snake = self._get_snake()
        food = self._get_food()
        heading = snake.direction

        ray_features = self._cast_rays(bounds, snake, food)

        dir_flags = (
            float(heading is Direction.LEFT),
            float(heading is Direction.RIGHT),
            float(heading is Direction.UP),
            float(heading is Direction.DOWN),
        )

        food_flags = (
            float(food is not None and food.position.x < snake.head.x),
            float(food is not None and food.position.x > snake.head.x),
            float(food is not None and food.position.y < snake.head.y),
            float(food is not None and food.position.y > snake.head.y),
        )

        f_s, t_s = self._flood_and_tail_metrics(bounds, snake, food, heading)
        f_r, t_r = self._flood_and_tail_metrics(
            bounds, snake, food, self._resolve_relative_direction(heading, 1)
        )
        f_l, t_l = self._flood_and_tail_metrics(
            bounds, snake, food, self._resolve_relative_direction(heading, 2)
        )

        features = [*ray_features, *dir_flags, *food_flags, f_s, f_r, f_l]
        if self.use_tail_bfs:
            features.extend((t_s, t_r, t_l))

        return np.array(features, dtype=np.float32)

    def _get_info(self) -> dict[str, Any]:
        session = self._app.resources.require(GameSessionState)
        snake = self._get_snake()
        return {
            "score": session.score,
            "snake_length": snake.length,
            "ticks": session.ticks,
            "steps_without_food": self._steps_without_food,
            "death_reason": session.death_reason.name,
        }

    def _get_snake(self) -> SnakeBody:
        _, snake = next(self._app.world.query_one(SnakeBody))
        return snake

    def _get_food(self) -> FoodItem | None:
        entries = list(self._app.world.query_one(FoodItem))
        return entries[0][1] if entries else None

    def _ensure_renderer(self) -> None:
        if self._renderer is not None:
            return
        import pygame

        from snake_game.pygame_client.assets import SpriteAssets
        from snake_game.pygame_client.background import build_background_surface
        from snake_game.pygame_client.hud import HudRenderer
        from snake_game.pygame_client.renderer import PygameRenderer

        if self.render_mode == "human" and sys.platform == "win32":
            if os.environ.get("SDL_VIDEODRIVER") != "dummy":
                try:
                    ctypes.windll.shcore.SetProcessDpiAwareness(2)
                except (AttributeError, OSError):
                    pass

        pygame.init()
        if self.render_mode == "human":
            self._window = pygame.display.set_mode(
                (self.config.window_width, self.config.window_height)
            )
            pygame.display.set_caption(f"{self.config.title} — RL Agent")
            self._clock = pygame.time.Clock()
        else:
            self._window = pygame.Surface(
                (self.config.window_width, self.config.window_height)
            )

        assets = SpriteAssets(
            self.config.assets_dir,
            self.config.theme.tile_size,
            hud_icon_size=28,
        )
        if self.render_mode == "human":
            pygame.display.set_icon(assets.apple)

        background = build_background_surface(self.config)
        hud = HudRenderer(self.config, assets)
        self._renderer = PygameRenderer(self.config, background, assets, hud)

    def _render_frame(self) -> np.ndarray | None:
        import pygame

        self._ensure_renderer()
        session = self._app.resources.require(GameSessionState)
        snake = self._get_snake()
        foods = [food for _, food in self._app.world.query_one(FoodItem)]

        self._renderer.render(self._window, session, snake, foods)

        if self.render_mode == "human":
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._user_quit_requested = True
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    self._user_quit_requested = True
            pygame.display.flip()
            if self._clock is not None:
                self._clock.tick(self.metadata["render_fps"])
            return None

        return np.transpose(
            np.array(pygame.surfarray.pixels3d(self._window)),
            axes=(1, 0, 2),
        )
