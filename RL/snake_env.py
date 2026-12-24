"""Gymnasium environment wrapper around the decoupled Snake domain simulation."""

from __future__ import annotations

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
    step_penalty: float = 0.0
    adaptive_starvation_threshold: int | None = None
    adaptive_starvation_floor: int = 0


class SnakeEnv(gym.Env[np.ndarray | dict[str, np.ndarray], int]):
    """Gymnasium Env for the classic Snake simulation with relative actions (35/38/41-dim or Dict)."""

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
        use_food_bfs: bool = False,
        use_cnn_grid: bool = False,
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
        self.use_food_bfs = use_food_bfs
        self.use_cnn_grid = use_cnn_grid
        self.metadata = {
            "render_modes": ["human", "rgb_array"],
            "render_fps": max(1, int(round(self.config.timing.ticks_per_second))),
        }

        # Relative actions: 0 = straight, 1 = right, 2 = left
        self.action_space = spaces.Discrete(3)
        # Vector feature breakdown in [0.0, 1.0]:
        #   [0..23]  : 8-direction raycasts x 3 (1/wall_dist, 1/body_dist, 1/food_dist)
        #   [24..27] : 4 one-hot direction flags (left, right, up, down)
        #   [28..31] : 4 food-relative direction flags (left, right, up, down)
        #   [32..34] : 3 BFS flood-fill reachable-space fractions (straight, right, left)
        #   [35..37] : (when use_tail_bfs=True) 3 binary tail-reachability BFS flags
        #   [38..40] : (when use_food_bfs=True) 3 normalized BFS shortest-path-to-food distances
        vec_dim = 35 + (3 if self.use_tail_bfs else 0) + (3 if self.use_food_bfs else 0)
        vec_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(vec_dim,),
            dtype=np.float32,
        )
        if self.use_cnn_grid:
            h, w = self.config.grid.height, self.config.grid.width
            self.observation_space = spaces.Dict(
                {
                    "grid": spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=(3, h, w),
                        dtype=np.float32,
                    ),
                    "vec": vec_space,
                }
            )
        else:
            self.observation_space = vec_space

        self._app = App()
        self._sim = SnakeSimulationPlugin(self.config)
        self._app.add_plugin(self._sim)
        self._app.startup()

        self._steps_without_food: int = 0
        self._user_quit_requested: bool = False
        self._ate_apple_this_step: bool = False
        self._app.events.subscribe(AppleEatenEvent, self._on_apple_eaten)

        # Border-padded grid template & per-state caches for fast equivalent BFS metrics.
        self._bfs_template_dims: tuple[int, int] | None = None
        self._bfs_template: bytearray = bytearray()
        self._metrics_cache_key: Any = None
        self._metrics_cache_val: tuple[tuple[bool, float, float], ...] = ()
        self._food_dist_cache_key: Any = None
        self._food_dist_cache_val: tuple[float, float, float] = (1.0, 1.0, 1.0)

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
            threshold = self.reward_config.adaptive_starvation_threshold
            if threshold is not None and snake.length >= threshold:
                max_starvation_steps = max(
                    max_starvation_steps,
                    self.reward_config.adaptive_starvation_floor,
                )
            if self._steps_without_food >= max_starvation_steps:
                truncated = True
                reward = self.reward_config.starvation
            else:
                if food is not None:
                    new_dist = abs(snake.head.x - food.position.x) + abs(snake.head.y - food.position.y)
                    if new_dist < prev_dist:
                        reward = self.reward_config.closer
                    elif new_dist > prev_dist:
                        reward = self.reward_config.farther
                reward += self.reward_config.step_penalty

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
        body_set = {(seg.x, seg.y) for seg in list(snake.segments)[1:]}
        food_xy = (food.position.x, food.position.y) if food is not None else None
        head = snake.head
        hx, hy = head.x, head.y
        w, h = bounds.width, bounds.height
        features: list[float] = []

        for dx, dy in _RAY_DIRS:
            step = 1
            x = hx + dx
            y = hy + dy
            body_inv = 0.0
            food_inv = 0.0

            while 0 <= x < w and 0 <= y < h:
                pos = (x, y)
                if body_inv == 0.0 and pos in body_set:
                    body_inv = 1.0 / step
                if food_inv == 0.0 and food_xy is not None and pos == food_xy:
                    food_inv = 1.0 / step
                step += 1
                x += dx
                y += dy

            wall_inv = 1.0 / step
            features.extend((wall_inv, body_inv, food_inv))

        return features

    def _get_bfs_template(self, w: int, h: int) -> tuple[bytearray, int]:
        """Return a (w+2)x(h+2) bytearray template with 1-cell solid outer border and its stride."""
        stride = w + 2
        if self._bfs_template_dims != (w, h):
            tmpl = bytearray(stride * (h + 2))
            for x in range(stride):
                tmpl[x] = 1
                tmpl[(h + 1) * stride + x] = 1
            for y in range(1, h + 1):
                row_start = y * stride
                tmpl[row_start] = 1
                tmpl[row_start + w + 1] = 1
            self._bfs_template_dims = (w, h)
            self._bfs_template = tmpl
        return self._bfs_template, stride

    def _run_padded_bfs(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        start: GridPos,
        will_grow: bool,
    ) -> tuple[float, float, bytearray]:
        """Run a single border-padded BFS and return (flood_frac, tail_reach, visited_grid)."""
        w = bounds.width
        h = bounds.height
        tmpl, stride = self._get_bfs_template(w, h)
        grid = tmpl.copy()

        segments = list(snake.segments)
        blocked_segments = segments if will_grow else segments[:-1]
        total_free = max(1, (w * h) - len(blocked_segments))

        for seg in blocked_segments:
            grid[(seg.y + 1) * stride + (seg.x + 1)] = 1

        tail = snake.tail
        tail_idx = (tail.y + 1) * stride + (tail.x + 1)
        start_idx = (start.y + 1) * stride + (start.x + 1)

        grid[start_idx] = 2
        queue = [start_idx]
        q_append = queue.append
        qi = 0

        while qi < len(queue):
            idx = queue[qi]
            qi += 1
            n_idx = idx - 1
            if not grid[n_idx]:
                grid[n_idx] = 2
                q_append(n_idx)
            n_idx = idx + 1
            if not grid[n_idx]:
                grid[n_idx] = 2
                q_append(n_idx)
            n_idx = idx - stride
            if not grid[n_idx]:
                grid[n_idx] = 2
                q_append(n_idx)
            n_idx = idx + stride
            if not grid[n_idx]:
                grid[n_idx] = 2
                q_append(n_idx)

        reachable = len(queue)
        if not will_grow:
            reached_tail = grid[tail_idx] == 2
        else:
            # While eating, tail stays solid for 1 tick; require >=2 open tiles and a visited neighbor of tail.
            reached_tail = reachable >= 2 and (
                grid[tail_idx - 1] == 2
                or grid[tail_idx + 1] == 2
                or grid[tail_idx - stride] == 2
                or grid[tail_idx + stride] == 2
            )

        return min(1.0, reachable / total_free), (1.0 if reached_tail else 0.0), grid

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

        flood_frac, tail_reach, _ = self._run_padded_bfs(bounds, snake, start, will_grow)
        return flood_frac, tail_reach

    def _compute_candidate_metrics(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
    ) -> tuple[tuple[bool, float, float], ...]:
        """Return ((is_collision, flood_frac, tail_reach), ...) for [straight, right, left], cached per state."""
        session = self._app.resources.require(GameSessionState)
        food_pos = food.position if food is not None else None
        cache_key = (
            id(self._app.world),
            bounds.width,
            bounds.height,
            session.ticks,
            snake.direction,
            snake.pending_growth,
            food_pos,
            tuple(snake.segments),
        )
        if self._metrics_cache_key == cache_key:
            return self._metrics_cache_val

        stride = bounds.width + 2
        heading = snake.direction
        # Store prior BFS runs for same-tick connected-component reuse: (will_grow, grid, flood_frac, tail_reach)
        prior_bfs: list[tuple[bool, bytearray, float, float]] = []
        results: list[tuple[bool, float, float]] = []

        for action_idx in (0, 1, 2):
            cand_dir = self._resolve_relative_direction(heading, action_idx)
            start = snake.head.moved(cand_dir)
            if not is_within_bounds(start, bounds):
                results.append((True, 0.0, 0.0))
                continue

            will_grow = (food_pos is not None and start == food_pos) or snake.pending_growth > 0
            if check_self_collision(start, snake.segments, will_grow=will_grow):
                results.append((True, 0.0, 0.0))
                continue

            start_idx = (start.y + 1) * stride + (start.x + 1)
            reused = False
            for prev_grow, prev_grid, prev_f, prev_t in prior_bfs:
                if prev_grow == will_grow and prev_grid[start_idx] == 2:
                    results.append((False, prev_f, prev_t))
                    reused = True
                    break

            if not reused:
                f_frac, t_reach, grid = self._run_padded_bfs(bounds, snake, start, will_grow)
                prior_bfs.append((will_grow, grid, f_frac, t_reach))
                results.append((False, f_frac, t_reach))

        cached = tuple(results)
        self._metrics_cache_key = cache_key
        self._metrics_cache_val = cached
        return cached

    def _compute_food_bfs_distances(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
    ) -> tuple[float, float, float]:
        """Compute normalized BFS shortest-path distance to food for [straight, right, left]."""
        if food is None:
            return (1.0, 1.0, 1.0)

        session = self._app.resources.require(GameSessionState)
        food_pos = food.position
        cache_key = (
            id(self._app.world),
            bounds.width,
            bounds.height,
            session.ticks,
            snake.direction,
            snake.pending_growth,
            food_pos,
            tuple(snake.segments),
        )
        if self._food_dist_cache_key == cache_key:
            return self._food_dist_cache_val

        w, h = bounds.width, bounds.height
        tmpl, stride = self._get_bfs_template(w, h)
        norm = float(max(1, w * h))
        heading = snake.direction

        results = [1.0, 1.0, 1.0]
        target_indices: dict[int, int] = {}

        for action_idx in (0, 1, 2):
            cand_dir = self._resolve_relative_direction(heading, action_idx)
            start = snake.head.moved(cand_dir)
            if not is_within_bounds(start, bounds):
                continue
            will_grow = (start == food_pos) or snake.pending_growth > 0
            if check_self_collision(start, snake.segments, will_grow=will_grow):
                continue
            if start == food_pos:
                results[action_idx] = 0.0
            else:
                target_indices[(start.y + 1) * stride + (start.x + 1)] = action_idx

        if target_indices:
            grid = tmpl.copy()
            segments = list(snake.segments)
            blocked_segments = segments if snake.pending_growth > 0 else segments[:-1]
            for seg in blocked_segments:
                grid[(seg.y + 1) * stride + (seg.x + 1)] = 1

            food_idx = (food_pos.y + 1) * stride + (food_pos.x + 1)
            grid[food_idx] = 2
            frontier = [food_idx]
            depth = 0
            remaining = len(target_indices)

            # Reverse level-by-level BFS from food discovers exact distance to all open starts simultaneously.
            while frontier and remaining > 0:
                depth += 1
                next_frontier: list[int] = []
                nf_append = next_frontier.append
                for idx in frontier:
                    for n_idx in (idx - 1, idx + 1, idx - stride, idx + stride):
                        if not grid[n_idx]:
                            grid[n_idx] = 2
                            nf_append(n_idx)
                            a_idx = target_indices.get(n_idx)
                            if a_idx is not None:
                                results[a_idx] = min(1.0, depth / norm)
                                remaining -= 1
                frontier = next_frontier

        cached = (float(results[0]), float(results[1]), float(results[2]))
        self._food_dist_cache_key = cache_key
        self._food_dist_cache_val = cached
        return cached

    def _build_spatial_grid(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
    ) -> np.ndarray:
        """Build a (3, H, W) float32 grid: [head, food, linear neck->tail body-age gradient]."""
        grid = np.zeros((3, bounds.height, bounds.width), dtype=np.float32)
        head = snake.head
        grid[0, head.y, head.x] = 1.0
        if food is not None:
            grid[1, food.position.y, food.position.x] = 1.0

        body = list(snake.segments)[1:]
        n_body = len(body)
        if n_body == 1:
            seg = body[0]
            grid[2, seg.y, seg.x] = 1.0
        elif n_body > 1:
            denom = n_body - 1
            for idx, seg in enumerate(body):
                grid[2, seg.y, seg.x] = np.float32(1.0 - 0.95 * (idx / denom))
        return grid

    def _get_obs(self) -> np.ndarray | dict[str, np.ndarray]:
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

        (_, f_s, t_s), (_, f_r, t_r), (_, f_l, t_l) = self._compute_candidate_metrics(bounds, snake, food)

        features = [*ray_features, *dir_flags, *food_flags, f_s, f_r, f_l]
        if self.use_tail_bfs:
            features.extend((t_s, t_r, t_l))
        if self.use_food_bfs:
            d_s, d_r, d_l = self._compute_food_bfs_distances(bounds, snake, food)
            features.extend((d_s, d_r, d_l))

        vec = np.array(features, dtype=np.float32)
        if self.use_cnn_grid:
            return {
                "grid": self._build_spatial_grid(bounds, snake, food),
                "vec": vec,
            }
        return vec

    def action_masks(self) -> np.ndarray:
        """Return valid relative actions [straight, right, left] as shape (3,) bool mask."""
        bounds = self._app.resources.require(GridBounds)
        snake = self._get_snake()
        food = self._get_food()

        metrics = self._compute_candidate_metrics(bounds, snake, food)
        collides = [m[0] for m in metrics]
        flood_fracs = [m[1] for m in metrics]
        tail_reaches = [m[2] for m in metrics]

        primary = [not collides[i] and tail_reaches[i] >= 0.5 for i in range(3)]
        if any(primary):
            return np.array(primary, dtype=bool)

        # Fallback Tier 1: no move reaches the tail; keep non-collision moves with max flood fill.
        non_colliding_indices = [i for i in range(3) if not collides[i]]
        if non_colliding_indices:
            max_flood = max(flood_fracs[i] for i in non_colliding_indices)
            tier1 = [
                (not collides[i]) and (flood_fracs[i] >= max_flood - 1e-9)
                for i in range(3)
            ]
            return np.array(tier1, dtype=bool)

        # Fallback Tier 2: all 3 moves are immediate collisions; allow all to avoid empty mask crash.
        return np.array([True, True, True], dtype=bool)

    def _get_info(self) -> dict[str, Any]:
        session = self._app.resources.require(GameSessionState)
        snake = self._get_snake()
        return {
            "score": session.score,
            "snake_length": snake.length,
            "ticks": session.ticks,
            "steps_without_food": self._steps_without_food,
            "death_reason": session.death_reason.name,
            "won": session.phase is GamePhase.WON,
            "action_mask": self.action_masks(),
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
