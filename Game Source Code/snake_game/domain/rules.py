"""Pure, deterministic simulation rules and helper functions for Snake."""

from __future__ import annotations

import random
from collections import deque

from snake_game.domain.components import GridBounds, TurnBuffer
from snake_game.domain.types import Direction, GridPos


def is_within_bounds(pos: GridPos, bounds: GridBounds) -> bool:
    """Return True if pos lies inside [0, width) x [0, height)."""
    return 0 <= pos.x < bounds.width and 0 <= pos.y < bounds.height


def check_self_collision(
    next_head: GridPos,
    segments: deque[GridPos],
    will_grow: bool,
) -> bool:
    """Return True if next_head collides with a segment that remains occupied after the step."""
    # When not growing, the current tail vacates its cell on the exact same tick.
    body_to_check = list(segments) if will_grow else list(segments)[:-1]
    return next_head in body_to_check


def pick_random_free_cell(
    bounds: GridBounds,
    occupied: set[GridPos],
    rng: random.Random,
) -> GridPos | None:
    """Uniformly sample an unoccupied cell on the grid, or None if the board is full."""
    total_cells = bounds.width * bounds.height
    if len(occupied) >= total_cells:
        return None

    # Fast rejection sampling when board occupancy is low; deterministic exhaustive scan otherwise.
    if len(occupied) < total_cells // 2:
        while True:
            candidate = GridPos(
                rng.randrange(bounds.width),
                rng.randrange(bounds.height),
            )
            if candidate not in occupied:
                return candidate

    free_cells = [
        GridPos(x, y)
        for y in range(bounds.height)
        for x in range(bounds.width)
        if GridPos(x, y) not in occupied
    ]
    return rng.choice(free_cells) if free_cells else None


def create_initial_snake_segments(bounds: GridBounds, initial_length: int) -> deque[GridPos]:
    """Build horizontal snake centered in the grid facing RIGHT."""
    center_x = bounds.width // 2
    center_y = bounds.height // 2
    return deque(GridPos(center_x - offset, center_y) for offset in range(initial_length))


def try_queue_direction(
    turn_buffer: TurnBuffer,
    current_direction: Direction,
    target_direction: Direction,
) -> bool:
    """Enqueue target_direction if valid relative to the latest effective direction."""
    if len(turn_buffer.pending) >= turn_buffer.max_buffered:
        return False
    effective_dir = turn_buffer.pending[-1] if turn_buffer.pending else current_direction
    if target_direction is effective_dir or target_direction.is_opposite(effective_dir):
        return False
    turn_buffer.pending.append(target_direction)
    return True
