"""Zero-retraining evaluation of v4.1 (ppo_snake_v4_1.zip) with length-adaptive starvation timeout (v4.2)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from sb3_contrib import MaskablePPO
import torch

_RL_DIR = Path(__file__).resolve().parent
if str(_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_RL_DIR))

from snake_env import RewardConfig, SnakeEnv

_BEST_REWARD_PATH = _RL_DIR / "tuning_results" / "best_reward_config.json"
_MODEL_PATH = _RL_DIR / "models" / "ppo_snake_v4_1.zip"
_V4_1_SUMMARY_PATH = _RL_DIR / "models" / "v4_1_eval_summary.json"
_OUT_SUMMARY_PATH = _RL_DIR / "models" / "v4_2_eval_summary.json"
_HOLDOUT_SEEDS: tuple[int, ...] = tuple(1001 + i for i in range(10))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ppo_snake_v4_1.zip with adaptive starvation threshold (v4.2)."
    )
    parser.add_argument("--model", type=Path, default=_MODEL_PATH, help="Checkpoint path to evaluate.")
    parser.add_argument("--threshold", type=int, default=600, help="Snake length activating floor (default: 600).")
    parser.add_argument("--floor", type=int, default=250_000, help="Minimum starvation steps when length >= threshold.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU worker count (default: 8).")
    return parser.parse_args()


def load_v4_2_reward_config(
    threshold: int = 600,
    floor: int = 250_000,
    path: Path = _BEST_REWARD_PATH,
) -> RewardConfig:
    """Load rand_06 RewardConfig with opt-in adaptive starvation timeout enabled."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["adaptive_starvation_threshold"] = threshold
    payload["adaptive_starvation_floor"] = floor
    return RewardConfig(**payload)


def _eval_single_seed(
    model_path_str: str,
    seed: int,
    reward_payload: dict[str, Any],
) -> dict[str, Any]:
    torch.set_num_threads(1)
    rcfg = RewardConfig(**reward_payload)
    model = MaskablePPO.load(model_path_str, device="cpu")
    env = SnakeEnv(
        render_mode=None,
        reward_config=rcfg,
        use_tail_bfs=True,
        use_food_bfs=True,
        use_cnn_grid=False,
    )
    try:
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            action, _ = model.predict(
                obs,
                deterministic=True,
                action_masks=env.action_masks(),
            )
            obs, _, term, trunc, info = env.step(int(action))
            done = term or trunc

        score = int(info["score"])
        length = int(info["snake_length"])
        ep_ticks = int(info["ticks"])
        board_tiles = env.config.grid.width * env.config.grid.height
        reason = "WIN" if info.get("won") else str(info["death_reason"])
        return {
            "seed": seed,
            "score": score,
            "length": length,
            "board_coverage_pct": round(100.0 * length / board_tiles, 2),
            "ticks": ep_ticks,
            "ticks_per_apple": round(ep_ticks / max(1, score), 2),
            "death_reason": reason,
        }
    finally:
        env.close()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    rcfg = load_v4_2_reward_config(threshold=args.threshold, floor=args.floor)
    reward_payload = {
        "eat_apple": rcfg.eat_apple,
        "collision": rcfg.collision,
        "closer": rcfg.closer,
        "farther": rcfg.farther,
        "starvation": rcfg.starvation,
        "starvation_multiplier": rcfg.starvation_multiplier,
        "step_penalty": rcfg.step_penalty,
        "adaptive_starvation_threshold": rcfg.adaptive_starvation_threshold,
        "adaptive_starvation_floor": rcfg.adaptive_starvation_floor,
    }
    print(f"Evaluating {args.model.name} with v4.2 RewardConfig: {rcfg}", flush=True)

    max_workers = min(max(1, args.workers), len(_HOLDOUT_SEEDS))
    results_by_seed: dict[int, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_eval_single_seed, str(args.model), seed, reward_payload): seed
            for seed in _HOLDOUT_SEEDS
        }
        for fut in as_completed(futures):
            ep = fut.result()
            results_by_seed[ep["seed"]] = ep
            print(
                f"  Seed {ep['seed']} done | Score: {ep['score']:4d} | Len: {ep['length']:4d} "
                f"({ep['board_coverage_pct']:5.1f}%) | Ticks: {ep['ticks']:7,d} | "
                f"TPA: {ep['ticks_per_apple']:6.1f} | Reason: {ep['death_reason']}",
                flush=True,
            )

    episodes = [results_by_seed[s] for s in _HOLDOUT_SEEDS]
    scores = [e["score"] for e in episodes]
    ticks = [e["ticks"] for e in episodes]
    tpas = [e["ticks_per_apple"] for e in episodes]

    wall_deaths = sum(1 for e in episodes if e["death_reason"] == "WALL_COLLISION")
    self_deaths = sum(1 for e in episodes if e["death_reason"] == "SELF_COLLISION")
    starvation_timeouts = sum(1 for e in episodes if e["death_reason"] == "NONE")
    wins = sum(1 for e in episodes if e["death_reason"] == "WIN")

    summary: dict[str, Any] = {
        "model_path": str(args.model),
        "reward_config": reward_payload,
        "eval_seconds": round(time.perf_counter() - t0, 1),
        "mean": round(float(np.mean(scores)), 3),
        "min": int(min(scores)),
        "max": int(max(scores)),
        "mean_board_coverage_pct": round(float(np.mean([e["board_coverage_pct"] for e in episodes])), 2),
        "max_board_coverage_pct": round(float(max(e["board_coverage_pct"] for e in episodes)), 2),
        "mean_ticks": round(float(np.mean(ticks)), 1),
        "mean_tpa": round(float(np.mean(tpas)), 2),
        "wall_deaths": wall_deaths,
        "self_deaths": self_deaths,
        "starvation_timeouts": starvation_timeouts,
        "wins": wins,
        "episodes": episodes,
    }

    if _V4_1_SUMMARY_PATH.exists():
        v41_data = json.loads(_V4_1_SUMMARY_PATH.read_text(encoding="utf-8"))["v4_1_promoted_winner"]
        v41_eps = {e["seed"]: e for e in v41_data["episodes"]}
        per_seed_delta = []
        for ep in episodes:
            b = v41_eps[ep["seed"]]
            per_seed_delta.append(
                {
                    "seed": ep["seed"],
                    "v4_1_score": b["score"],
                    "v4_2_score": ep["score"],
                    "delta_score": ep["score"] - b["score"],
                    "v4_1_ticks": b["ticks"],
                    "v4_2_ticks": ep["ticks"],
                    "v4_2_coverage_pct": ep["board_coverage_pct"],
                    "v4_2_reason": ep["death_reason"],
                }
            )
        summary["v4_1_baseline"] = {
            "mean": v41_data["holdout_mean"],
            "min": v41_data["min_score"],
            "max": v41_data["max_score"],
            "mean_ticks": v41_data["mean_ticks"],
            "mean_tpa": v41_data["mean_ticks_per_apple"],
        }
        summary["per_seed_delta"] = per_seed_delta

    _OUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== v4.2 Adaptive Starvation Holdout Summary (Seeds 1001-1010) ===", flush=True)
    print(
        f"v4.2 Mean: {summary['mean']:.1f} | Min: {summary['min']} | Max: {summary['max']} "
        f"({summary['max_board_coverage_pct']:.1f}% fill) | Mean Ticks: {summary['mean_ticks']:,.1f} | "
        f"Mean TPA: {summary['mean_tpa']:.2f} | W/S/NONE/WIN: "
        f"{wall_deaths}/{self_deaths}/{starvation_timeouts}/{wins} | Time: {summary['eval_seconds']}s",
        flush=True,
    )
    print(f"Saved summary -> {_OUT_SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
