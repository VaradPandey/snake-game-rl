"""Train v3 PPO agent from scratch using 38-dim (tail-BFS) obs, rand_06 rewards, LR decay, and EvalCallback."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import sys

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch

_RL_DIR = Path(__file__).resolve().parent
if str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from snake_env import RewardConfig, SnakeEnv

_BEST_REWARD_PATH = _RL_DIR / "tuning_results" / "best_reward_config.json"
_BEST_MODEL_DIR = _RL_DIR / "models" / "v3_best"
_EVAL_LOG_DIR = _RL_DIR / "logs" / "v3_eval"
_FINAL_MODEL_PATH = _RL_DIR / "models" / "ppo_snake_v3"
_TB_LOG_DIR = _RL_DIR / "logs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO v3 agent with tail-reachability BFS.")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=500_000,
        help="Total training timesteps (default: 500000).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=8,
        help="Number of parallel CPU environments (default: 8).",
    )
    parser.add_argument(
        "--eval-freq",
        type=int,
        default=25_000,
        help="Evaluate deterministically every N total timesteps (default: 25000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    return parser.parse_args()


def load_best_reward_config(path: Path = _BEST_REWARD_PATH) -> RewardConfig:
    """Load tuned rand_06 RewardConfig from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return RewardConfig(**payload)


def linear_schedule(initial_value: float = 3e-4, final_value: float = 1e-5) -> Callable[[float], float]:
    """Decay learning rate linearly from initial_value (start) down to final_value (end)."""

    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return func


def _make_env(seed: int, reward_config: RewardConfig):
    def _init():
        torch.set_num_threads(1)
        env = SnakeEnv(render_mode=None, reward_config=reward_config, use_tail_bfs=True)
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def main() -> None:
    args = parse_args()
    reward_config = load_best_reward_config()
    print(f"Loaded rand_06 RewardConfig: {reward_config}", flush=True)

    _BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    _TB_LOG_DIR.mkdir(parents=True, exist_ok=True)

    n_steps = max(256, 8192 // max(1, args.n_envs))
    env_fns = [_make_env(args.seed + i, reward_config) for i in range(args.n_envs)]
    train_env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)

    eval_env = DummyVecEnv([_make_env(args.seed + 5000, reward_config)])
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(_BEST_MODEL_DIR),
        log_path=str(_EVAL_LOG_DIR),
        eval_freq=max(args.eval_freq // max(1, args.n_envs), 1),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    try:
        policy_kwargs = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=linear_schedule(3e-4, 1e-5),
            n_steps=n_steps,
            verbose=1,
            device="cpu",
            tensorboard_log=str(_TB_LOG_DIR),
            policy_kwargs=policy_kwargs,
            seed=args.seed,
        )
        model.learn(total_timesteps=args.timesteps, callback=eval_callback, tb_log_name="PPO_v3")
        model.save(str(_FINAL_MODEL_PATH))
        print(f"Saved final v3 model to {_FINAL_MODEL_PATH}.zip")
        print(f"Best checkpoint saved by EvalCallback to {_BEST_MODEL_DIR / 'best_model.zip'}")
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
