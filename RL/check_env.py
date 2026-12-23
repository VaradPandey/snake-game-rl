"""Verify SnakeEnv compliance with Gymnasium and Stable-Baselines3 env_checker."""

from __future__ import annotations

from stable_baselines3.common.env_checker import check_env

from snake_env import SnakeEnv


def main() -> None:
    configs = [
        ("v2 (35-dim)", dict(use_tail_bfs=False, use_food_bfs=False, use_cnn_grid=False)),
        ("v3/v4 (38-dim)", dict(use_tail_bfs=True, use_food_bfs=False, use_cnn_grid=False)),
        ("v4.1 (41-dim)", dict(use_tail_bfs=True, use_food_bfs=True, use_cnn_grid=False)),
        ("v5 (Dict grid+41-vec)", dict(use_tail_bfs=True, use_food_bfs=True, use_cnn_grid=True)),
    ]

    for label, kwargs in configs:
        env = SnakeEnv(render_mode=None, **kwargs)
        try:
            check_env(env, warn=True)
            obs, info = env.reset(seed=42)
            if isinstance(obs, dict):
                obs_desc = {k: (v.shape, str(v.dtype)) for k, v in obs.items()}
            else:
                obs_desc = f"shape={obs.shape}, dtype={obs.dtype}"
            print(f"check_env({label}) passed! obs={obs_desc}")

            if kwargs["use_tail_bfs"]:
                print(f"  Action space: {env.action_space}, initial info keys: {sorted(info.keys())}")
                total_reward = 0.0
                mask = env.action_masks()
                for step_idx in range(25):
                    mask = env.action_masks()
                    assert mask.shape == (3,) and mask.dtype == bool and bool(mask.any()), (
                        f"Invalid action mask: {mask}"
                    )
                    valid_actions = [i for i, ok in enumerate(mask) if ok]
                    action = int(env.np_random.choice(valid_actions))
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    if terminated or truncated:
                        print(
                            f"  Episode ended at step {step_idx + 1} "
                            f"(terminated={terminated}, truncated={truncated}, info={info})"
                        )
                        obs, info = env.reset()
                        break
                print(
                    f"  Action masks & rollout check passed (last mask={mask.tolist()}, "
                    f"cumulative reward={total_reward:.2f})."
                )
        finally:
            env.close()


if __name__ == "__main__":
    main()
