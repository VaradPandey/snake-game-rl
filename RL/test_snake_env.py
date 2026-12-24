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

        # Eating an apple in open space is STILL tail-safe (reaches tail's neighbor with >=2 open tiles),
        # whereas eating inside a sealed 1-tile pocket is unsafe (tail_reach=0.0, masked False).
        food.position = GridPos(2, 1)
        obs_eat_open = env._get_obs()
        assert obs_eat_open[37] == 1.0
        assert bool(env.action_masks()[2]) is True

        # Sealed 1-tile pocket at (0,0) with apple inside: head=(1,0) facing LEFT toward (0,0),
        # body=(1,1)->(0,1)->(0,2)->(1,2)->(2,2)->(2,1)->(2,0) seals (0,0) completely!
        snake.direction = Direction.LEFT
        snake.segments.clear()
        snake.segments.extend(
            [
                GridPos(1, 0),
                GridPos(1, 1),
                GridPos(0, 1),
                GridPos(0, 2),
                GridPos(1, 2),
                GridPos(2, 2),
                GridPos(2, 1),
                GridPos(2, 0),
            ]
        )
        food.position = GridPos(0, 0)
        obs_eat_trap = env._get_obs()
        assert obs_eat_trap[35] == 0.0
    finally:
        env.close()


def test_action_masks_collision_and_tail_cutoff() -> None:
    env = SnakeEnv(
        render_mode=None,
        config=GameConfig(grid=GridConfig(6, 6, 3), seed=5),
        use_tail_bfs=True,
    )
    try:
        env.reset(seed=5)
        snake = env._get_snake()
        food = env._get_food()
        assert food is not None

        # 1. Immediate wall collision on RIGHT turn: head=(5, 0) facing RIGHT
        #    -> straight=(6,0)[WALL], right=(5,1)[OPEN], left=(5,-1)[WALL]
        snake.direction = Direction.RIGHT
        snake.segments.clear()
        snake.segments.extend([GridPos(5, 0), GridPos(4, 0), GridPos(3, 0)])
        food.position = GridPos(2, 2)
        mask_wall = env.action_masks()
        assert mask_wall.dtype == bool and mask_wall.shape == (3,)
        assert list(mask_wall) == [False, True, False]

        # 2. Tail-cutoff move masked False while tail-safe move stays True (6x6 U-pocket)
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
        mask_pocket = env.action_masks()
        # straight & right enter sealed 3-tile pocket (tail cutoff); left is open to tail
        assert list(mask_pocket) == [False, False, True]
    finally:
        env.close()


def test_action_masks_fallback_tier1_and_tier2() -> None:
    env = SnakeEnv(
        render_mode=None,
        config=GameConfig(grid=GridConfig(6, 6, 3), seed=6),
        use_tail_bfs=True,
    )
    try:
        env.reset(seed=6)
        snake = env._get_snake()
        food = env._get_food()
        assert food is not None

        # Tier 1: All moves cut off tail, while non-collision moves exist:
        # Head=(2,2) facing RIGHT; body walls off col 1 & row 1 & col 3?
        # Simpler: Head=(2,1) facing DOWN, snake completely splits board in half horizontally
        # across row 2 except (3,1) vs (1,1), with tail on the far side of an unbroken wall:
        # segments: (2,1)->(2,0)->(3,0) blocked? No, put unbroken wall across col 2:
        # (2,1)[H] -> (2,2) -> (2,3) -> (2,4) -> (2,5) -> (3,5) -> (4,5) -> (5,5)
        # Wait: at (2,1) facing UP: straight=(2,0)[open to left & right], right=(3,1), left=(1,1).
        # To cut tail (5,5) off from BOTH sides: put head=(1,1) facing UP, body:
        # (1,1)->(1,2)->(0,2) ... wait:
        # Right half open (cols 3..5 -> 15+ tiles), left col 0 is 2 tiles, tail at (5,5) is walled off behind (0,3)..(5,3)!
        # Let's build:
        # (2,2)[H] facing UP -> straight=(2,1), right=(3,2), left=(1,2):
        # Body forms horizontal wall across row 3: (2,2)->(1,2)->(0,2) (Wait: we want (1,2) open!)
        # (2,2)[H] facing UP -> (2,3)->(1,3)->(0,3)->(0,4)->(1,4)->(2,4)->(3,4)->(4,4)->(5,4)->(5,3)->(4,3)->(3,3)!!
        # Wait: (2,2)->(2,3) leaves (3,2) connected to (3,3)? No, (3,3) is blocked! (4,3) is blocked! (5,3) is blocked!
        # Wait: (0,3),(1,3),(2,3),(3,3),(4,3),(5,3) are ALL blocked! So rows 0..2 are completely cut off from tail (3,3)? Wait (3,3) is adjacent to (3,2), and tail (3,3) vacates if not growing!
        # Add one more tail segment (3,3)->(3,4)? Already used -> (4,3)->(5,3)->(5,5):
        # Segments: (2,2)[H] -> (2,3) -> (3,3) -> (4,3) -> (5,3) -> (5,4) -> (4,4) -> (3,4) -> (2,4) -> (1,4) -> (0,4) -> (0,5) -> (1,5)
        # Wait: (1,3) & (0,3) open, so left side connects to bottom! Block (1,3) & (0,3) first:
        # (2,2)[H] -> (3,2)? No, put head at (0,2) facing RIGHT:
        # (0,2)[H] -> (0,3) -> (1,3) -> (2,3) -> (3,3) -> (4,3) -> (5,3) -> (5,4) -> (4,4) -> (3,4)
        # Check from (0,2)[H] facing RIGHT:
        # - straight=(1,2) -> open to ALL of rows 0..2 (16 tiles!), cut off from tail (3,4) by unbroken row 3!
        # - right=(0,3) -> body collision!
        # - left=(0,1) -> open to ALL of rows 0..2 (same 16 tiles!), cut off from tail (3,4)!
        # Even better: make straight=(1,2) enter a 1-tile corner while left=(0,1) has 15 tiles!
        # Add (2,2) to snake? No, head=(0,1) facing DOWN?
        # With (0,2)[H] facing RIGHT: straight=(1,2) and left=(0,1) tie at max flood while right=(0,3) is False!
        snake.direction = Direction.RIGHT
        snake.segments.clear()
        snake.segments.extend(
            [
                GridPos(0, 2),
                GridPos(0, 3),
                GridPos(1, 3),
                GridPos(2, 3),
                GridPos(3, 3),
                GridPos(4, 3),
                GridPos(5, 3),
                GridPos(5, 4),
                GridPos(4, 4),
                GridPos(3, 4),
            ]
        )
        food.position = GridPos(5, 0)
        mask_tier1 = env.action_masks()
        assert list(mask_tier1) == [True, False, True]

        # Tier 2: All 3 moves are immediate collisions -> fallback [True, True, True]
        # Head at (0, 0) facing LEFT:
        # - straight=(-1,0)[WALL], right=(0,-1)[WALL], left=(0,1)[BODY]
        snake.direction = Direction.LEFT
        snake.segments.clear()
        snake.segments.extend([GridPos(0, 0), GridPos(0, 1), GridPos(1, 1), GridPos(1, 0)])
        food.position = GridPos(5, 5)
        mask_tier2 = env.action_masks()
        assert list(mask_tier2) == [True, True, True]
    finally:
        env.close()


def test_maskable_ppo_subprocvecenv_smoke() -> None:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    def make_env(i: int):
        def _init():
            torch.set_num_threads(1)
            e = SnakeEnv(
                render_mode=None,
                config=GameConfig(grid=GridConfig(10, 10, 3), seed=20 + i),
                use_tail_bfs=True,
            )
            e.reset(seed=20 + i)
            return e

        return _init

    vec_env = SubprocVecEnv([make_env(0), make_env(1)])
    try:
        model = MaskablePPO("MlpPolicy", vec_env, n_steps=64, batch_size=32, device="cpu", seed=1)
        model.learn(total_timesteps=128)
    finally:
        vec_env.close()


def test_food_bfs_shortest_path_features() -> None:
    env = SnakeEnv(
        render_mode=None,
        config=GameConfig(grid=GridConfig(6, 6, 3), seed=7),
        use_tail_bfs=True,
        use_food_bfs=True,
        use_cnn_grid=False,
    )
    try:
        obs, _ = env.reset(seed=7)
        assert obs.shape == (41,) and obs.dtype == np.float32
        snake = env._get_snake()
        food = env._get_food()
        assert food is not None

        # 1. Eating move returns 0.0; non-eating open moves return small positive distance.
        snake.direction = Direction.RIGHT
        snake.segments.clear()
        snake.segments.extend([GridPos(2, 2), GridPos(1, 2), GridPos(0, 2)])
        food.position = GridPos(3, 2)  # straight ahead -> eats on this tick!
        obs = env._get_obs()
        assert obs[38] == 0.0
        assert 0.0 < obs[39] < 1.0
        assert 0.0 < obs[40] < 1.0

        # 2. Detour around vertical body wall makes blocked-side BFS distance larger than open side:
        # Head=(2,2) facing UP: straight=(2,1), right=(3,2), left=(1,2)
        # Body wall separates straight/left from right: (2,2)->(2,3)->(2,4)->(3,4) and food at (4,2)?
        # Wait put body wall at (3,1) and (3,2) via:
        # (2,2)[H]->(3,2)->(3,1)->(3,0) ... wait head facing RIGHT:
        # Put wall along col 3 rows 0..3 from (2,2)[H]->(2,3)->(3,3)->(3,2)->(3,1)->(3,0) while facing LEFT?
        # Easier: head=(2,2) facing UP, body=(2,3)->(1,3)->(1,2)->(1,1)->(1,0):
        # Wait: Left=(1,2) collides -> 1.0! Straight=(2,1) vs Right=(3,2) with food at (3,0):
        # Right=(3,2) reaches (3,0) in 2 steps (3,1)->(3,0), whereas Straight=(2,1) reaches (3,0) in 2 steps (2,0)->(3,0).
        # With food at (3,3) and (2,2) facing UP:
        # Right=(3,2) is 1 step from (3,3), Straight=(2,1) must go around (3,1)->(3,2)->(3,3) = 3 steps!
        snake.direction = Direction.UP
        snake.segments.clear()
        snake.segments.extend([GridPos(2, 2), GridPos(2, 3), GridPos(1, 3), GridPos(1, 2), GridPos(0, 2)])
        food.position = GridPos(3, 3)
        obs_detour = env._get_obs()
        # Left=(1,2) is solid non-tail body collision -> 1.0; Straight=(2,1) > Right=(3,2) -> 3/36 vs 1/36
        assert np.isclose(obs_detour[38], 3.0 / 36.0)
        assert np.isclose(obs_detour[39], 1.0 / 36.0)
        assert obs_detour[40] == 1.0

        # 3. Sealed food pocket unreachable from open outside -> 1.0
        snake.direction = Direction.RIGHT
        snake.segments.clear()
        snake.segments.extend(
            [
                GridPos(0, 2),
                GridPos(0, 3),
                GridPos(1, 3),
                GridPos(2, 3),
                GridPos(3, 3),
                GridPos(4, 3),
                GridPos(5, 3),
                GridPos(5, 4),
                GridPos(5, 5),
            ]
        )
        food.position = GridPos(1, 5)
        obs_sealed = env._get_obs()
        assert obs_sealed[38] == 1.0
        assert obs_sealed[39] == 1.0
        assert obs_sealed[40] == 1.0
    finally:
        env.close()


def test_spatial_grid_channels_and_body_age_gradient() -> None:
    env = SnakeEnv(
        render_mode=None,
        config=GameConfig(grid=GridConfig(8, 8, 3), seed=8),
        use_tail_bfs=True,
        use_food_bfs=True,
        use_cnn_grid=True,
    )
    try:
        check_env(env, warn=True)
        obs, _ = env.reset(seed=8)
        assert isinstance(obs, dict)
        assert obs["grid"].shape == (3, 8, 8) and obs["grid"].dtype == np.float32
        assert obs["vec"].shape == (41,) and obs["vec"].dtype == np.float32

        snake = env._get_snake()
        food = env._get_food()
        assert food is not None

        snake.direction = Direction.RIGHT
        snake.segments.clear()
        snake.segments.extend([GridPos(4, 3), GridPos(3, 3), GridPos(2, 3), GridPos(1, 3), GridPos(1, 4)])
        food.position = GridPos(6, 5)

        obs = env._get_obs()
        assert isinstance(obs, dict)
        g = obs["grid"]
        assert g.min() >= 0.0 and g.max() <= 1.0

        # Channel 0: Head at (y=3, x=4) = 1.0, sum == 1.0
        assert g[0, 3, 4] == 1.0 and np.isclose(g[0].sum(), 1.0)
        # Channel 1: Food at (y=5, x=6) = 1.0, sum == 1.0
        assert g[1, 5, 6] == 1.0 and np.isclose(g[1].sum(), 1.0)
        # Channel 2: Body gradient linearly decays from 1.0 (neck at (3,3)) down to 0.05 (tail at (1,4))
        assert np.isclose(g[2, 3, 3], 1.0)
        assert np.isclose(g[2, 3, 2], 1.0 - 0.95 / 3.0)
        assert np.isclose(g[2, 3, 1], 1.0 - 2.0 * 0.95 / 3.0)
        assert np.isclose(g[2, 4, 1], 0.05)
        assert g[2, 3, 4] == 0.0  # head cell is 0 in body-age channel
    finally:
        env.close()


def test_maskable_ppo_multi_input_subprocvecenv_smoke() -> None:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from train_v5 import SnakeMultiInputExtractor

    cfg = RewardConfig(
        eat_apple=16.77,
        collision=-10.35,
        closer=0.09,
        farther=-0.146,
        starvation=-8.36,
        starvation_multiplier=200,
        step_penalty=-0.01,
    )

    def make_env(i: int):
        def _init():
            torch.set_num_threads(1)
            e = SnakeEnv(
                render_mode=None,
                config=GameConfig(grid=GridConfig(12, 12, 3), seed=30 + i),
                reward_config=cfg,
                use_tail_bfs=True,
                use_food_bfs=True,
                use_cnn_grid=True,
            )
            e.reset(seed=30 + i)
            return e

        return _init

    vec_env = SubprocVecEnv([make_env(0), make_env(1)])
    try:
        model = MaskablePPO(
            "MultiInputPolicy",
            vec_env,
            n_steps=64,
            batch_size=32,
            device="cpu",
            seed=1,
            policy_kwargs=dict(
                features_extractor_class=SnakeMultiInputExtractor,
                normalize_images=False,
                net_arch=[64, 64],
            ),
        )
        model.learn(total_timesteps=128)
    finally:
        vec_env.close()


def test_adaptive_starvation_below_and_above_threshold() -> None:
    rcfg = RewardConfig(
        starvation=-8.36,
        starvation_multiplier=120,
        adaptive_starvation_threshold=600,
        adaptive_starvation_floor=250_000,
    )
    env = SnakeEnv(
        render_mode=None,
        config=GameConfig(grid=GridConfig(32, 32, 3), seed=40),
        reward_config=rcfg,
    )
    try:
        env.reset(seed=40)
        snake = env._get_snake()
        food = env._get_food()
        assert food is not None
        snake.direction = Direction.RIGHT
        # 1. Below threshold (length 3 < 600): truncates at 120 * 3 = 360 steps.
        snake.segments.clear()
        snake.segments.extend([GridPos(5, 5), GridPos(4, 5), GridPos(3, 5)])
        food.position = GridPos(0, 0)
        env._steps_without_food = 120 * 3 - 1
        _, reward, term, trunc, _ = env.step(0)
        assert reward == -8.36 and trunc and not term

        # 2. At/above threshold (length 600 >= 600): cap widens to max(120 * 600, 250_000) = 250_000.
        env.reset(seed=40)
        snake = env._get_snake()
        food = env._get_food()
        assert food is not None
        snake.direction = Direction.RIGHT
        # Place a valid 600-tile snake body filling rows 10..28, leaving row 5 open at head (5,5)
        body: list[GridPos] = [GridPos(5, 5), GridPos(4, 5), GridPos(3, 5)]
        for y in range(10, 32):
            xs = range(32) if y % 2 == 0 else range(31, -1, -1)
            for x in xs:
                if len(body) < 600:
                    body.append(GridPos(x, y))
        snake.segments.clear()
        snake.segments.extend(body)
        assert snake.length == 600
        food.position = GridPos(0, 0)

        # At 120 * 600 = 72,000 steps without food, it must NOT truncate yet.
        env._steps_without_food = 120 * 600
        _, _, term, trunc, _ = env.step(0)
        assert not term and not trunc

        # At 250,000 steps without food, it truncates cleanly.
        env._steps_without_food = 250_000 - 1
        _, reward, term, trunc, _ = env.step(0)
        assert reward == -8.36 and trunc and not term
    finally:
        env.close()


def test_default_reward_config_preserves_linear_starvation() -> None:
    rcfg = RewardConfig(starvation=-8.36, starvation_multiplier=120)
    assert rcfg.adaptive_starvation_threshold is None
    assert rcfg.adaptive_starvation_floor == 0
    env = SnakeEnv(
        render_mode=None,
        config=GameConfig(grid=GridConfig(32, 32, 3), seed=41),
        reward_config=rcfg,
    )
    try:
        env.reset(seed=41)
        snake = env._get_snake()
        food = env._get_food()
        assert food is not None
        snake.direction = Direction.RIGHT
        body: list[GridPos] = [GridPos(5, 5), GridPos(4, 5), GridPos(3, 5)]
        for y in range(10, 32):
            xs = range(32) if y % 2 == 0 else range(31, -1, -1)
            for x in xs:
                if len(body) < 600:
                    body.append(GridPos(x, y))
        snake.segments.clear()
        snake.segments.extend(body)
        food.position = GridPos(0, 0)

        env._steps_without_food = 120 * 600 - 1
        _, reward, term, trunc, _ = env.step(0)
        assert reward == -8.36 and trunc and not term
    finally:
        env.close()
