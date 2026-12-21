"""Unit tests verifying RL/snake_env.py spaces, observations, rewards, and truncation."""

from __future__ import annotations

import numpy as np
from stable_baselines3.common.env_checker import check_env

from snake_env import RewardConfig, SnakeEnv
from snake_game.config import GameConfig, GridConfig
from snake_game.domain import Direction, GridPos


def test_sb3_check_env_passes() -> None:
    env = SnakeEnv(render_mode=None)
    try:
        check_env(env, warn=True)
    finally:
        env.close()


def test_observation_vector_and_relative_actions() -> None:
    env = SnakeEnv(render_mode=None, config=GameConfig(grid=GridConfig(10, 10, 3), seed=1))
    obs, _ = env.reset(seed=1)
    assert obs.shape == (35,)
    assert obs.dtype == np.float32
    assert np.all((obs >= 0.0) & (obs <= 1.0))

    snake = env._get_snake()
    food = env._get_food()
    assert food is not None

    # Place snake at (5, 5) facing RIGHT, food at (3, 2) (left & up, off-axis).
    snake.direction = Direction.RIGHT
    snake.segments.clear()
    snake.segments.extend([GridPos(5, 5), GridPos(4, 5), GridPos(3, 5)])
    food.position = GridPos(3, 2)

    obs = env._get_obs()
    # Ray 0 is UP (0, -1): distance to wall (y < 0) is 6 -> 1/6; no body, no food.
    assert np.isclose(obs[0], 1.0 / 6.0)
    assert obs[1] == 0.0
    assert obs[2] == 0.0
    # Ray 6 is LEFT (-1, 0): hits body segment (4, 5) at dist=1 -> body_inv=1.0.
    assert np.isclose(obs[6 * 3 + 1], 1.0)
    # Direction one-hot [24..27]: [left, right, up, down] -> right=1.
    assert list(obs[24:28]) == [0.0, 1.0, 0.0, 0.0]
    # Food relative [28..31]: [left, right, up, down] -> left=1, up=1.
    assert list(obs[28:32]) == [1.0, 0.0, 1.0, 0.0]
    # Flood fill [32..34]: [straight, right, left] all open (~1.0 on open board).
    assert all(val > 0.9 for val in obs[32:35])

    # Action 2 = turn LEFT from RIGHT -> UP (moves closer to y=2 -> +0.1 reward).
    obs, reward, terminated, truncated, _ = env.step(2)
    assert reward == 0.1
    assert not terminated and not truncated
    assert env._get_snake().direction is Direction.UP
    assert list(obs[24:28]) == [0.0, 0.0, 1.0, 0.0]


def test_flood_fill_detects_wall_and_pocket_traps() -> None:
    env = SnakeEnv(render_mode=None, config=GameConfig(grid=GridConfig(6, 6, 3), seed=5))
    env.reset(seed=5)
    snake = env._get_snake()
    food = env._get_food()
    assert food is not None

    # Head at (2, 1) facing DOWN:
    # - straight (DOWN -> (2, 2)) and right (LEFT -> (1, 1)) enter a sealed 3-tile pocket {(2, 2), (1, 2), (1, 1)}
    # - left (RIGHT -> (3, 1)) opens to the rest of the 6x6 board (22 of 25 free cells)
    snake.direction = Direction.DOWN
    snake.segments.clear()
    snake.segments.extend(
        [
            GridPos(2, 1),
            GridPos(2, 0),
            GridPos(1, 0),
            GridPos(0, 0),
            GridPos(0, 1),
            GridPos(0, 2),
            GridPos(0, 3),
            GridPos(1, 3),
            GridPos(2, 3),
            GridPos(3, 3),
            GridPos(3, 2),
            GridPos(4, 2),
        ]
    )
    food.position = GridPos(5, 5)
    obs = env._get_obs()
    flood_straight, flood_right, flood_left = obs[32], obs[33], obs[34]
    assert np.isclose(flood_straight, 3.0 / 25.0)
    assert np.isclose(flood_right, 3.0 / 25.0)
    assert flood_left > 0.7


def test_eat_collision_and_distance_rewards() -> None:
    env = SnakeEnv(render_mode=None, config=GameConfig(grid=GridConfig(10, 10, 3), seed=2))
    env.reset(seed=2)
    snake = env._get_snake()
    food = env._get_food()
    assert food is not None

    # Place food directly ahead (straight=0) -> +10.0 reward and length +1.
    snake.direction = Direction.RIGHT
    snake.segments.clear()
    snake.segments.extend([GridPos(5, 5), GridPos(4, 5), GridPos(3, 5)])
    food.position = GridPos(6, 5)
    _, reward, terminated, truncated, info = env.step(0)
    assert reward == 10.0
    assert not terminated and not truncated
    assert info["snake_length"] == 4

    # Place food to the left, step RIGHT away from it -> -0.1 reward.
    food = env._get_food()
    assert food is not None
    food.position = GridPos(0, 5)
    _, reward, terminated, truncated, _ = env.step(0)
    assert reward == -0.1
    assert not terminated and not truncated

    # Walk straight into right wall (x=9 -> x=10) -> -10.0 and terminated=True.
    snake = env._get_snake()
    snake.segments[0] = GridPos(9, 5)
    _, reward, terminated, truncated, _ = env.step(0)
    assert reward == -10.0
    assert terminated and not truncated


def test_starvation_truncation_after_100_times_length_steps() -> None:
    env = SnakeEnv(render_mode=None, config=GameConfig(grid=GridConfig(32, 32, 3), seed=3))
    env.reset(seed=3)
    snake = env._get_snake()
    food = env._get_food()
    assert food is not None

    # Keep food at (0, 0) and set _steps_without_food right before limit (100 * 3 = 300).
    food.position = GridPos(0, 0)
    env._steps_without_food = 100 * snake.length - 1
    _, reward, terminated, truncated, _ = env.step(0)
    assert reward == -5.0
    assert truncated and not terminated


def test_rgb_array_render_mode(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    env = SnakeEnv(render_mode="rgb_array")
    try:
        env.reset(seed=4)
        frame = env.render()
        assert isinstance(frame, np.ndarray)
        assert frame.dtype == np.uint8
        assert frame.shape == (env.config.window_height, env.config.window_width, 3)
    finally:
        env.close()


def test_custom_reward_config_applied() -> None:
    rcfg = RewardConfig(
        eat_apple=20.0,
        collision=-15.0,
        closer=0.25,
        farther=-0.3,
        starvation=-8.0,
        starvation_multiplier=50,
    )
    env = SnakeEnv(
        render_mode=None,
        config=GameConfig(grid=GridConfig(10, 10, 3), seed=9),
        reward_config=rcfg,
    )
    try:
        env.reset(seed=9)
        snake = env._get_snake()
        food = env._get_food()
        assert food is not None
        snake.direction = Direction.RIGHT
        snake.segments.clear()
        snake.segments.extend([GridPos(5, 5), GridPos(4, 5), GridPos(3, 5)])
        food.position = GridPos(6, 5)
        _, reward, _, _, _ = env.step(0)
        assert reward == 20.0

        food = env._get_food()
        assert food is not None
        food.position = GridPos(0, 5)
        _, reward, _, _, _ = env.step(0)
        assert reward == -0.3

        env._steps_without_food = 50 * snake.length - 1
        _, reward, term, trunc, _ = env.step(0)
        assert reward == -8.0 and trunc and not term
    finally:
        env.close()


def test_tail_bfs_38_dim_and_eat_vs_walkable_tail() -> None:
    env = SnakeEnv(
        render_mode=None,
        config=GameConfig(grid=GridConfig(6, 6, 3), seed=5),
        use_tail_bfs=True,
    )
    try:
        check_env(env, warn=True)
        obs, _ = env.reset(seed=5)
        assert obs.shape == (38,)
        assert obs.dtype == np.float32
        assert np.all((obs >= 0.0) & (obs <= 1.0))

        snake = env._get_snake()
        food = env._get_food()
        assert food is not None

        # Use the 6x6 U-pocket setup where head=(2,1) facing DOWN:
        # - straight (2,2) & right (1,1) are sealed from tail (4,2) -> tail_reach=0.0
        # - left (3,1) is open to tail (4,2) -> tail_reach=1.0
        snake.direction = Direction.DOWN
        snake.segments.clear()
        snake.segments.extend(
            [
                GridPos(2, 1),
                GridPos(2, 0),
                GridPos(1, 0),
                GridPos(0, 0),
                GridPos(0, 1),
                GridPos(0, 2),
                GridPos(0, 3),
                GridPos(1, 3),
                GridPos(2, 3),
                GridPos(3, 3),
                GridPos(3, 2),
                GridPos(4, 2),
            ]
        )
        food.position = GridPos(5, 5)
        obs = env._get_obs()
        assert list(obs[35:38]) == [0.0, 0.0, 1.0]

        # Closed 2x2 loop: head=(2,2) facing RIGHT, body=(2,3)->(3,3)->(3,2)[tail].
        snake.direction = Direction.RIGHT
        snake.segments.clear()
        snake.segments.extend([GridPos(2, 2), GridPos(2, 3), GridPos(3, 3), GridPos(3, 2)])
        food.position = GridPos(0, 0)
        obs_no_eat = env._get_obs()
        # Straight=(3,2) is the vacated tail tip (walkable -> flood>0, tail_reach=1.0).
        assert obs_no_eat[32] > 0.0
        assert obs_no_eat[35] == 1.0

        # If an apple sits on (2,1) (LEFT turn from RIGHT), eating keeps tail (3,2) solid,
        # so tail_idx is NOT walkable on that eating move (tail_reach=0.0).
        food.position = GridPos(2, 1)
        obs_eat_left = env._get_obs()
        assert obs_eat_left[37] == 0.0
    finally:
        env.close()
