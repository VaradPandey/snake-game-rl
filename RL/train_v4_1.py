"""Train v4.1 MaskablePPO agent on 41-dim (Tail-BFS + Food-BFS) flat SnakeEnv with rand_06 rewards."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch

_RL_DIR = Path(__file__).resolve().parent
if str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from snake_env import RewardConfig, SnakeEnv

_BEST_REWARD_PATH = _RL_DIR / "tuning_results" / "best_reward_config.json"
_BEST_MODEL_DIR = _RL_DIR / "models" / "v4_1_best"
_EVAL_LOG_DIR = _RL_DIR / "logs" / "v4_1_eval"
_FINAL_MODEL_PATH = _RL_DIR / "models" / "ppo_snake_v4_1_final"
_PROMOTED_MODEL_PATH = _RL_DIR / "models" / "ppo_snake_v4_1"
_EVAL_SUMMARY_PATH = _RL_DIR / "models" / "v4_1_eval_summary.json"
_TB_LOG_DIR = _RL_DIR / "logs"
_HOLDOUT_SEEDS: tuple[int, ...] = tuple(1001 + i for i in range(10))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MaskablePPO v4.1 (41-dim MlpPolicy) on SnakeEnv.")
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
    """Load exact tuned rand_06 RewardConfig (starvation_multiplier=120, step_penalty=0.0)."""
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
        env = SnakeEnv(
            render_mode=None,
            reward_config=reward_config,
            use_tail_bfs=True,
            use_food_bfs=True,
            use_cnn_grid=False,
        )
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def evaluate_holdout(
    model_path: Path,
    reward_config: RewardConfig,
    seeds: tuple[int, ...] = _HOLDOUT_SEEDS,
) -> dict[str, Any]:
    """Evaluate a saved v4.1 MaskablePPO checkpoint deterministically with action masks."""
    model = MaskablePPO.load(str(model_path), device="cpu")
    env = SnakeEnv(
        render_mode=None,
        reward_config=reward_config,
        use_tail_bfs=True,
        use_food_bfs=True,
        use_cnn_grid=False,
    )
    episodes: list[dict[str, Any]] = []
    reasons: dict[str, int] = {"WALL_COLLISION": 0, "SELF_COLLISION": 0, "NONE": 0}

    try:
        for s in seeds:
            obs, info = env.reset(seed=s)
            done = False
            while not done:
                action, _ = model.predict(
                    obs,
                    deterministic=True,
                    action_masks=env.action_masks(),
                )
                obs, _, term, trunc, info = env.step(int(action))
                done = term or trunc
            reason = str(info["death_reason"])
            reasons[reason] = reasons.get(reason, 0) + 1
            score = int(info["score"])
            ep_ticks = int(info["ticks"])
            episodes.append(
                {
                    "seed": s,
                    "score": score,
                    "snake_length": int(info["snake_length"]),
                    "ticks": ep_ticks,
                    "ticks_per_apple": round(ep_ticks / max(1, score), 2),
                    "death_reason": reason,
                }
            )
    finally:
        env.close()

    scores = [e["score"] for e in episodes]
    ticks = [e["ticks"] for e in episodes]
    mean_tpa = float(np.mean([e["ticks"] / max(1, e["score"]) for e in episodes]))
    return {
        "model_path": str(model_path),
        "holdout_mean": round(float(np.mean(scores)), 3),
        "min_score": int(min(scores)),
        "max_score": int(max(scores)),
        "mean_ticks": round(float(np.mean(ticks)), 1),
        "mean_ticks_per_apple": round(mean_tpa, 2),
        "death_reasons": reasons,
        "episodes": episodes,
    }


def _selection_key(metrics: dict[str, Any]) -> tuple[float, int, int, float, int]:
    wall_deaths = int(metrics["death_reasons"].get("WALL_COLLISION", 0))
    return (
        float(metrics["holdout_mean"]),
        int(metrics["min_score"]),
        -wall_deaths,
        -float(metrics["mean_ticks_per_apple"]),
        int(metrics["max_score"]),
    )


def main() -> None:
    torch.set_num_threads(1)
    args = parse_args()
    reward_config = load_best_reward_config()
    print(f"Loaded rand_06 RewardConfig (v4.1 A/B test): {reward_config}", flush=True)

    _BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    _EVAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    _TB_LOG_DIR.mkdir(parents=True, exist_ok=True)

    n_steps = max(256, 8192 // max(1, args.n_envs))
    env_fns = [_make_env(args.seed + i, reward_config) for i in range(args.n_envs)]
    train_env = SubprocVecEnv(env_fns) if args.n_envs > 1 else DummyVecEnv(env_fns)

    eval_env_fns = [_make_env(args.seed + 5000 + i, reward_config) for i in range(args.n_envs)]
    eval_env = SubprocVecEnv(eval_env_fns) if args.n_envs > 1 else DummyVecEnv(eval_env_fns)
    eval_callback = MaskableEvalCallback(
        eval_env,
        best_model_save_path=str(_BEST_MODEL_DIR),
        log_path=str(_EVAL_LOG_DIR),
        eval_freq=max(args.eval_freq // max(1, args.n_envs), 1),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    try:
        policy_kwargs = dict(net_arch=[128, 128])
        model = MaskablePPO(
            "MlpPolicy",
            train_env,
            learning_rate=linear_schedule(3e-4, 1e-5),
            n_steps=n_steps,
            clip_range=0.2,
            verbose=1,
            device="cpu",
            tensorboard_log=str(_TB_LOG_DIR),
            policy_kwargs=policy_kwargs,
            seed=args.seed,
        )
        model.learn(
            total_timesteps=args.timesteps,
            callback=eval_callback,
            tb_log_name="MaskablePPO_v4_1",
        )
        model.save(str(_FINAL_MODEL_PATH))
    finally:
        train_env.close()
        eval_env.close()

    best_eval_zip = _BEST_MODEL_DIR / "best_model.zip"
    final_zip = Path(f"{_FINAL_MODEL_PATH}.zip")
    promoted_zip = Path(f"{_PROMOTED_MODEL_PATH}.zip")

    best_eval_metrics = evaluate_holdout(best_eval_zip, reward_config)
    final_metrics = evaluate_holdout(final_zip, reward_config)

    if _selection_key(best_eval_metrics) >= _selection_key(final_metrics):
        winner_label = "v4_1_best/best_model.zip"
        winner_src = best_eval_zip
        winner_metrics = best_eval_metrics
    else:
        winner_label = "ppo_snake_v4_1_final.zip"
        winner_src = final_zip
        winner_metrics = final_metrics

    shutil.copy2(winner_src, promoted_zip)

    summary = {
        "winner_checkpoint": winner_label,
        "promoted_model_path": str(promoted_zip),
        "v4_1_best_eval": best_eval_metrics,
        "v4_1_final": final_metrics,
        "v4_1_promoted_winner": winner_metrics,
    }
    _EVAL_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== v4.1 Holdout Comparison (Seeds 1001-1010) ===", flush=True)
    print(
        f"v4.1 Best Eval (best_model.zip) : mean={best_eval_metrics['holdout_mean']:.1f}, "
        f"min={best_eval_metrics['min_score']}, max={best_eval_metrics['max_score']}, "
        f"tpa={best_eval_metrics['mean_ticks_per_apple']:.1f}, "
        f"reasons={best_eval_metrics['death_reasons']}",
        flush=True,
    )
    print(
        f"v4.1 Final (ppo_snake_v4_1_final): mean={final_metrics['holdout_mean']:.1f}, "
        f"min={final_metrics['min_score']}, max={final_metrics['max_score']}, "
        f"tpa={final_metrics['mean_ticks_per_apple']:.1f}, "
        f"reasons={final_metrics['death_reasons']}",
        flush=True,
    )
    print(f"Promoted {winner_label} -> {promoted_zip}", flush=True)


if __name__ == "__main__":
    main()
