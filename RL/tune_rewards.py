"""Two-stage Grid Search CV + Random Search CV for SnakeEnv reward tuning."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch

_RL_DIR = Path(__file__).resolve().parent
if str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from snake_env import RewardConfig, SnakeEnv

_RESULTS_DIR = _RL_DIR / "tuning_results"
_MODELS_DIR = _RESULTS_DIR / "models"
_FINAL_BEST_MODEL = _RL_DIR / "models" / "ppo_snake_best"

# 3 CV folds x 5 unseen seeds = 15 deterministic episodes per candidate.
_CV_FOLDS: tuple[tuple[int, ...], ...] = (
    (2001, 2002, 2003, 2004, 2005),
    (3001, 3002, 3003, 3004, 3005),
    (4001, 4002, 4003, 4004, 4005),
)
_HOLDOUT_SEEDS: tuple[int, ...] = tuple(1001 + i for i in range(10))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grid Search CV followed by Random Search CV for Snake PPO rewards."
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=500_000,
        help="Training timesteps per trial (default: 500000).",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=8,
        help="Parallel environments per trial (default: 8).",
    )
    parser.add_argument(
        "--random-trials",
        type=int,
        default=12,
        help="Number of Random Search CV trials around best grid point (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base seed for training and sampling (default: 42).",
    )
    parser.add_argument(
        "--skip-final-retrain",
        action="store_true",
        help="Skip final 500k confirmation retrain of the winning config.",
    )
    return parser.parse_args()


def _make_env(seed: int, reward_config: RewardConfig):
    def _init():
        torch.set_num_threads(1)
        env = SnakeEnv(render_mode=None, reward_config=reward_config)
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def build_grid_configs() -> list[tuple[str, RewardConfig]]:
    """Build 16-combination Grid Search around baseline (+10, -10, +0.1/-0.1, -5)."""
    eat_vals = [10.0, 15.0]
    coll_vals = [-10.0, -15.0]
    shaping_pairs = [(0.1, -0.1), (0.05, -0.05)]
    starve_vals = [-5.0, -10.0]

    configs: list[tuple[str, RewardConfig]] = []
    for idx, (eat, coll, (closer, farther), starve) in enumerate(
        product(eat_vals, coll_vals, shaping_pairs, starve_vals), start=1
    ):
        rcfg = RewardConfig(
            eat_apple=eat,
            collision=coll,
            closer=closer,
            farther=farther,
            starvation=starve,
            starvation_multiplier=100,
        )
        configs.append((f"grid_{idx:02d}", rcfg))
    return configs


def build_random_configs(
    center: RewardConfig,
    count: int,
    seed: int,
) -> list[tuple[str, RewardConfig]]:
    """Sample Random Search CV perturbations centered around the best Grid Search config."""
    rng = random.Random(seed + 999)
    configs: list[tuple[str, RewardConfig]] = []
    for idx in range(1, count + 1):
        eat = round(rng.uniform(center.eat_apple * 0.8, center.eat_apple * 1.4), 2)
        coll = round(rng.uniform(center.collision * 1.4, center.collision * 0.7), 2)
        closer = round(rng.uniform(max(0.02, center.closer * 0.4), center.closer * 1.8), 3)
        farther = round(rng.uniform(center.farther * 1.8, min(-0.02, center.farther * 0.4)), 3)
        starve = round(rng.uniform(center.starvation * 1.5, center.starvation * 0.5), 2)
        mult = rng.choice((80, 100, 120))
        rcfg = RewardConfig(
            eat_apple=eat,
            collision=coll,
            closer=closer,
            farther=farther,
            starvation=starve,
            starvation_multiplier=mult,
        )
        configs.append((f"rand_{idx:02d}", rcfg))
    return configs


def evaluate_cv(
    model: PPO,
    reward_config: RewardConfig,
    folds: tuple[tuple[int, ...], ...] = _CV_FOLDS,
) -> dict[str, Any]:
    """Run deterministic 3-fold CV across unseen seeds."""
    env = SnakeEnv(render_mode=None, reward_config=reward_config)
    fold_means: list[float] = []
    all_scores: list[int] = []
    all_ticks: list[int] = []
    reasons: dict[str, int] = {"WALL_COLLISION": 0, "SELF_COLLISION": 0, "NONE": 0}

    try:
        for fold_seeds in folds:
            fold_scores: list[int] = []
            for s in fold_seeds:
                obs, info = env.reset(seed=s)
                done = False
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, term, trunc, info = env.step(int(action))
                    done = term or trunc
                sc = int(info["score"])
                fold_scores.append(sc)
                all_scores.append(sc)
                all_ticks.append(int(info["ticks"]))
                reason = str(info["death_reason"])
                reasons[reason] = reasons.get(reason, 0) + 1
            fold_means.append(float(np.mean(fold_scores)))
    finally:
        env.close()

    return {
        "cv_mean_score": round(float(np.mean(all_scores)), 3),
        "cv_std_score": round(float(np.std(fold_means)), 3),
        "cv_min_score": int(min(all_scores)),
        "cv_max_score": int(max(all_scores)),
        "fold_means": [round(m, 3) for m in fold_means],
        "mean_ticks": round(float(np.mean(all_ticks)), 1),
        "death_reasons": reasons,
        "episode_scores": all_scores,
    }


def run_trial(
    trial_id: str,
    reward_config: RewardConfig,
    timesteps: int,
    n_envs: int,
    seed: int,
) -> dict[str, Any]:
    """Train one PPO candidate and return its CV evaluation record."""
    t0 = time.perf_counter()
    torch.set_num_threads(1)

    n_steps = max(256, 8192 // max(1, n_envs))
    env_fns = [_make_env(seed + i, reward_config) for i in range(n_envs)]
    vec_env = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)

    model_path = _MODELS_DIR / trial_id
    try:
        policy_kwargs = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
        model = PPO(
            "MlpPolicy",
            vec_env,
            n_steps=n_steps,
            verbose=0,
            device="cpu",
            policy_kwargs=policy_kwargs,
            seed=seed,
        )
        model.learn(total_timesteps=timesteps)
        model.save(str(model_path))
    finally:
        vec_env.close()

    train_secs = round(time.perf_counter() - t0, 1)
    cv_metrics = evaluate_cv(model, reward_config)
    return {
        "trial_id": trial_id,
        "reward_config": asdict(reward_config),
        "timesteps": timesteps,
        "train_seconds": train_secs,
        "model_path": f"{model_path}.zip",
        **cv_metrics,
    }


def _load_existing(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _rank_key(rec: dict[str, Any]) -> tuple[float, float, int]:
    return (float(rec["cv_mean_score"]), -float(rec["cv_std_score"]), int(rec["cv_max_score"]))


def run_stage(
    stage_name: str,
    candidates: list[tuple[str, RewardConfig]],
    results_path: Path,
    timesteps: int,
    n_envs: int,
    seed: int,
) -> list[dict[str, Any]]:
    results = _load_existing(results_path)
    done_ids = {r["trial_id"] for r in results}

    print(f"\n=== Starting {stage_name} ({len(candidates)} trials, {timesteps:,} steps each) ===", flush=True)
    for idx, (trial_id, rcfg) in enumerate(candidates, start=1):
        if trial_id in done_ids:
            existing = next(r for r in results if r["trial_id"] == trial_id)
            print(
                f"[{idx}/{len(candidates)}] {trial_id} (cached) -> cv_mean={existing['cv_mean_score']:.2f}, max={existing['cv_max_score']}",
                flush=True,
            )
            continue

        print(f"[{idx}/{len(candidates)}] Training {trial_id} | {asdict(rcfg)}", flush=True)
        record = run_trial(trial_id, rcfg, timesteps, n_envs, seed)
        results.append(record)
        _save_json(results_path, results)
        print(
            f"  -> {trial_id} done in {record['train_seconds']}s | "
            f"cv_mean={record['cv_mean_score']:.2f} (+/-{record['cv_std_score']:.2f}), "
            f"max={record['cv_max_score']}, folds={record['fold_means']}",
            flush=True,
        )

    ranked = sorted(results, key=_rank_key, reverse=True)
    best = ranked[0]
    print(
        f"=== Best {stage_name}: {best['trial_id']} | cv_mean={best['cv_mean_score']:.2f} | {best['reward_config']} ===",
        flush=True,
    )
    return results


def main() -> None:
    args = parse_args()
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Stage 1: Grid Search CV
    grid_candidates = build_grid_configs()
    grid_results = run_stage(
        "Stage 1: Grid Search CV",
        grid_candidates,
        _RESULTS_DIR / "grid_results.json",
        args.timesteps,
        args.n_envs,
        args.seed,
    )
    best_grid_rec = max(grid_results, key=_rank_key)
    best_grid_cfg = RewardConfig(**best_grid_rec["reward_config"])

    # Stage 2: Random Search CV centered around best Grid Search configuration
    random_candidates = build_random_configs(best_grid_cfg, args.random_trials, args.seed)
    random_results = run_stage(
        "Stage 2: Random Search CV",
        random_candidates,
        _RESULTS_DIR / "random_results.json",
        args.timesteps,
        args.n_envs,
        args.seed,
    )

    all_results = grid_results + random_results
    overall_best = max(all_results, key=_rank_key)
    winner_cfg = RewardConfig(**overall_best["reward_config"])

    # Stage 3: Final confirmation retrain & keep stronger of overall_best vs retrain
    selected_rec = overall_best
    if not args.skip_final_retrain:
        print(
            f"\n=== Stage 3: Retraining winning config ({overall_best['trial_id']}) for {args.timesteps:,} steps ===",
            flush=True,
        )
        final_rec = run_trial("final_winner", winner_cfg, args.timesteps, args.n_envs, args.seed + 7)
        overall_best["final_retrain_cv"] = final_rec
        if _rank_key(final_rec) > _rank_key(overall_best):
            selected_rec = final_rec

    best_model = PPO.load(selected_rec["model_path"], device="cpu")

    _FINAL_BEST_MODEL.parent.mkdir(parents=True, exist_ok=True)
    best_model.save(str(_FINAL_BEST_MODEL))

    holdout_metrics = evaluate_cv(best_model, winner_cfg, folds=(_HOLDOUT_SEEDS,))
    summary = {
        "best_grid": best_grid_rec,
        "overall_best": overall_best,
        "best_reward_config": asdict(winner_cfg),
        "final_model_path": f"{_FINAL_BEST_MODEL}.zip",
        "holdout_10ep_eval": holdout_metrics,
        "grid_ranked": sorted(grid_results, key=_rank_key, reverse=True),
        "random_ranked": sorted(random_results, key=_rank_key, reverse=True),
    }
    _save_json(_RESULTS_DIR / "best_reward_config.json", asdict(winner_cfg))
    _save_json(_RESULTS_DIR / "summary.json", summary)

    print("\n=== Tuning Complete ===", flush=True)
    print(f"Winning trial: {overall_best['trial_id']} (cv_mean={overall_best['cv_mean_score']:.2f})", flush=True)
    print(f"Winning RewardConfig: {asdict(winner_cfg)}", flush=True)
    print(
        f"Holdout 10-ep score: mean={holdout_metrics['cv_mean_score']:.2f}, "
        f"min={holdout_metrics['cv_min_score']}, max={holdout_metrics['cv_max_score']}",
        flush=True,
    )
    print(f"Saved best model to {_FINAL_BEST_MODEL}.zip", flush=True)


if __name__ == "__main__":
    main()
