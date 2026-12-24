"""Pure-Python/NumPy observation and action-mask extractors matching trained RL models."""

from __future__ import annotations

import numpy as np

from snake_game.ai.modes import ControlModeSpec
from snake_game.domain.components import FoodItem, GridBounds, SnakeBody
from snake_game.domain.rules import check_self_collision, is_within_bounds
from snake_game.domain.types import Direction, GridPos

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


def resolve_relative_direction(current: Direction, action: int) -> Direction:
    """Map relative action (0=straight, 1=right, 2=left) to cardinal Direction."""
    idx = _CLOCKWISE_DIRS.index(current)
    if action == 0:
        return current
    if action == 1:
        return _CLOCKWISE_DIRS[(idx + 1) % 4]
    return _CLOCKWISE_DIRS[(idx - 1) % 4]


class SnakeFeatureExtractor:
    """Stateless-per-tick feature builder and 3-tier safety action mask generator."""

    def __init__(self) -> None:
        self._bfs_template_dims: tuple[int, int] | None = None
        self._bfs_template: bytearray = bytearray()

    def _get_bfs_template(self, w: int, h: int) -> tuple[bytearray, int]:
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

    def _cast_rays(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
    ) -> list[float]:
        body_set = {(seg.x, seg.y) for seg in list(snake.segments)[1:]}
        food_xy = (food.position.x, food.position.y) if food is not None else None
        hx, hy = snake.head.x, snake.head.y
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

            features.extend((1.0 / step, body_inv, food_inv))

        return features

    def _run_padded_bfs(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        start: GridPos,
        will_grow: bool,
    ) -> tuple[float, float, bytearray]:
        w, h = bounds.width, bounds.height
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
            reached_tail = reachable >= 2 and (
                grid[tail_idx - 1] == 2
                or grid[tail_idx + 1] == 2
                or grid[tail_idx - stride] == 2
                or grid[tail_idx + stride] == 2
            )

        return min(1.0, reachable / total_free), (1.0 if reached_tail else 0.0), grid

    def compute_candidate_metrics(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
    ) -> tuple[tuple[bool, float, float], ...]:
        """Return ((is_collision, flood_frac, tail_reach), ...) for [straight, right, left]."""
        stride = bounds.width + 2
        food_pos = food.position if food is not None else None
        heading = snake.direction
        prior_bfs: list[tuple[bool, bytearray, float, float]] = []
        results: list[tuple[bool, float, float]] = []

        for action_idx in (0, 1, 2):
            cand_dir = resolve_relative_direction(heading, action_idx)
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

        return tuple(results)

    def compute_action_masks(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
        metrics: tuple[tuple[bool, float, float], ...] | None = None,
    ) -> np.ndarray:
        """Compute [straight, right, left] bool action mask with 3-tier fallback."""
        cand_metrics = metrics or self.compute_candidate_metrics(bounds, snake, food)
        collides = [m[0] for m in cand_metrics]
        flood_fracs = [m[1] for m in cand_metrics]
        tail_reaches = [m[2] for m in cand_metrics]

        primary = [not collides[i] and tail_reaches[i] >= 0.5 for i in range(3)]
        if any(primary):
            return np.array(primary, dtype=bool)

        non_colliding = [i for i in range(3) if not collides[i]]
        if non_colliding:
            max_flood = max(flood_fracs[i] for i in non_colliding)
            tier1 = [
                (not collides[i]) and (flood_fracs[i] >= max_flood - 1e-9)
                for i in range(3)
            ]
            return np.array(tier1, dtype=bool)

        return np.array([True, True, True], dtype=bool)

    def compute_food_bfs_distances(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
    ) -> tuple[float, float, float]:
        """Compute normalized BFS shortest-path distance to food for [straight, right, left]."""
        if food is None:
            return (1.0, 1.0, 1.0)

        w, h = bounds.width, bounds.height
        tmpl, stride = self._get_bfs_template(w, h)
        norm = float(max(1, w * h))
        food_pos = food.position
        heading = snake.direction

        results = [1.0, 1.0, 1.0]
        target_indices: dict[int, int] = {}

        for action_idx in (0, 1, 2):
            cand_dir = resolve_relative_direction(heading, action_idx)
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

        return (float(results[0]), float(results[1]), float(results[2]))

    def build_spatial_grid(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
    ) -> np.ndarray:
        """Build (3, H, W) float32 grid: [head, food, linear neck->tail body-age gradient]."""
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

    def _is_danger(
        self,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
        action_idx: int,
    ) -> float:
        cand_dir = resolve_relative_direction(snake.direction, action_idx)
        next_pos = snake.head.moved(cand_dir)
        if not is_within_bounds(next_pos, bounds):
            return 1.0
        will_grow = (food is not None and next_pos == food.position) or snake.pending_growth > 0
        return 1.0 if check_self_collision(next_pos, snake.segments, will_grow=will_grow) else 0.0

    def build_observation_and_mask(
        self,
        spec: ControlModeSpec,
        bounds: GridBounds,
        snake: SnakeBody,
        food: FoodItem | None,
    ) -> tuple[np.ndarray | dict[str, np.ndarray], np.ndarray]:
        """Return (obs, action_mask) for any ControlModeSpec."""
        heading = snake.direction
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

        if spec.obs_kind == "v1_11":
            dangers = tuple(self._is_danger(bounds, snake, food, i) for i in (0, 1, 2))
            vec = np.array([*dangers, *dir_flags, *food_flags], dtype=np.float32)
            mask = np.array([True, True, True], dtype=bool)
            return vec, mask

        metrics = self.compute_candidate_metrics(bounds, snake, food)
        mask = (
            self.compute_action_masks(bounds, snake, food, metrics=metrics)
            if spec.is_maskable
            else np.array([True, True, True], dtype=bool)
        )

        (_, f_s, t_s), (_, f_r, t_r), (_, f_l, t_l) = metrics
        ray_features = self._cast_rays(bounds, snake, food)
        features = [*ray_features, *dir_flags, *food_flags, f_s, f_r, f_l]
        if spec.use_tail_bfs:
            features.extend((t_s, t_r, t_l))
        if spec.use_food_bfs:
            d_s, d_r, d_l = self.compute_food_bfs_distances(bounds, snake, food)
            features.extend((d_s, d_r, d_l))

        vec = np.array(features, dtype=np.float32)
        if spec.use_cnn_grid:
            return {"grid": self.build_spatial_grid(bounds, snake, food), "vec": vec}, mask
        return vec, mask
