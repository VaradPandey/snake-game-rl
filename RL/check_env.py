"""Verify SnakeEnv compliance with Gymnasium and Stable-Baselines3 env_checker."""

from __future__ import annotations

from stable_baselines3.common.env_checker import check_env

from snake_env import SnakeEnv


def main() -> None:
    env = SnakeEnv(render_mode=None)
    try:
        check_env(env, warn=True)
        print("check_env passed successfully!")

        obs, info = env.reset(seed=42)
        print(f"Observation shape: {obs.shape}, dtype: {obs.dtype}, values: {obs}")
        print(f"Action space: {env.action_space}, initial info: {info}")

        total_reward = 0.0
        for step_idx in range(25):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                print(
                    f"Episode ended at step {step_idx + 1} "
                    f"(terminated={terminated}, truncated={truncated}, info={info})"
                )
                obs, info = env.reset()
                break
        print(f"Random rollout smoke check passed (cumulative reward: {total_reward:.2f}).")
    finally:
        env.close()


if __name__ == "__main__":
    main()
