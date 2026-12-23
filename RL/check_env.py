"""Verify SnakeEnv compliance with Gymnasium and Stable-Baselines3 env_checker."""

from __future__ import annotations

from stable_baselines3.common.env_checker import check_env

from snake_env import SnakeEnv


def main() -> None:
    for use_tail_bfs in (False, True):
        env = SnakeEnv(render_mode=None, use_tail_bfs=use_tail_bfs)
        try:
            check_env(env, warn=True)
            obs, info = env.reset(seed=42)
            print(
                f"check_env(use_tail_bfs={use_tail_bfs}) passed! "
                f"obs shape={obs.shape}, dtype={obs.dtype}"
            )
            if use_tail_bfs:
                print(f"Action space: {env.action_space}, initial info keys: {sorted(info.keys())}")
                total_reward = 0.0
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
                            f"Episode ended at step {step_idx + 1} "
                            f"(terminated={terminated}, truncated={truncated}, info={info})"
                        )
                        obs, info = env.reset()
                        break
                print(
                    f"Action masks & rollout check passed (last mask={mask.tolist()}, "
                    f"cumulative reward={total_reward:.2f})."
                )
        finally:
            env.close()


if __name__ == "__main__":
    main()
