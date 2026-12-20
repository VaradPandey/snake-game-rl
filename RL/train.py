"""Train a Stable-Baselines3 PPO agent headlessly on SnakeEnv (v2: raycasts + flood-fill)."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from snake_env import SnakeEnv

_RL_DIR = Path(__file__).resolve().parent
_DEFAULT_MODEL_PATH = _RL_DIR / "models" / "ppo_snake_v2"
_DEFAULT_LOG_DIR = _RL_DIR / "logs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO v2 agent on SnakeEnv.")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=500_000,
        help="Total training timesteps (default: 500000).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Number of parallel environments (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible training.",
    )
    return parser.parse_args()


def _make_env(seed: int):
    def _init():
        env = SnakeEnv(render_mode=None)
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def main() -> None:
    args = parse_args()
    _DEFAULT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    _DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)

    env_fns = [_make_env(args.seed + i) for i in range(args.n_envs)]
    vec_env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)

    try:
        policy_kwargs = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
        model = PPO(
            "MlpPolicy",
            vec_env,
            verbose=1,
            device="cpu",
            tensorboard_log=str(_DEFAULT_LOG_DIR),
            policy_kwargs=policy_kwargs,
            seed=args.seed,
        )
        model.learn(total_timesteps=args.timesteps, tb_log_name="PPO")
        model.save(str(_DEFAULT_MODEL_PATH))
        print(f"Saved trained model to {_DEFAULT_MODEL_PATH}.zip")
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
