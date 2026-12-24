"""Zero-retraining inference loop-breaker benchmark on champion ppo_snake_v4_1.zip."""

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

from loop_breaker import InferenceLoopBreaker
from snake_env import RewardConfig, SnakeEnv

_BEST_REWARD_PATH = _RL_DIR / "tuning_results" / "best_reward_config.json"
_MODEL_PATH = _RL_DIR / "models" / "ppo_snake_v4_1.zip"
_V4_1_SUMMARY_PATH = _RL_DIR / "models" / "v4_1_eval_summary.json"
_OUT_SUMMARY_PATH = _RL_DIR / "models" / "loop_breaker_eval_summary.json"
_HOLDOUT_SEEDS: tuple[int, ...] = tuple(1001 + i for i in range(10))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark inference loop-breaker strategies A (stochastic) and B (food_bfs) on v4.1."
    )
    parser.add_argument("--model", type=Path, default=_MODEL_PATH, help="Checkpoint path to evaluate.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel CPU workers (default: 8).")
    parser.add_argument("--stagnation-mult", type=float, default=2.0, help="Trigger stagnation at mult * length.")
    return parser.parse_args()


def load_v4_1_reward_config(path: Path = _BEST_REWARD_PATH) -> RewardConfig:
    """Load exact rand_06 RewardConfig (starvation_multiplier=120, step_penalty=0.0)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return RewardConfig(**payload)


def _eval_seed_worker(
    model_path_str: str,
    seed: int,
    strategy: str,
    stagnation_mult: float,
    reward_payload: dict[str, Any],
) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    rcfg = RewardConfig(**reward_payload)
    model = MaskablePPO.load(model_path_str, device="cpu")
    env = SnakeEnv(
        render_mode=None,
        reward_config=rcfg,
        use_tail_bfs=True,
        use_food_bfs=True,
        use_cnn_grid=False,
    )
    breaker = InferenceLoopBreaker(strategy=strategy, stagnation_multiplier=stagnation_mult)

    try:
        obs, info = env.reset(seed=seed)
        breaker.reset()
        done = False
        while not done:
            action = breaker.select_action(model, env, obs, action_mask=env.action_masks())
            obs, _, term, trunc, info = env.step(action)
            breaker.observe_step(info)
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
            "loop_triggers_fired": int(breaker.triggers_fired),
            "death_reason": reason,
        }
    finally:
        env.close()


def run_strategy(
    model_path: Path,
    strategy: str,
    stagnation_mult: float,
    reward_payload: dict[str, Any],
    workers: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    max_workers = min(max(1, workers), len(_HOLDOUT_SEEDS))
    by_seed: dict[int, dict[str, Any]] = {}

    print(f"\n--- Running Strategy={strategy!r} across {len(_HOLDOUT_SEEDS)} holdout seeds ({max_workers} workers) ---", flush=True)
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_eval_seed_worker, str(model_path), s, strategy, stagnation_mult, reward_payload): s
            for s in _HOLDOUT_SEEDS
        }
        for fut in as_completed(futures):
            ep = fut.result()
            by_seed[ep["seed"]] = ep
            print(
                f"  [{strategy}] Seed {ep['seed']} | Score: {ep['score']:4d} ({ep['board_coverage_pct']:5.1f}%) | "
                f"Ticks: {ep['ticks']:7,d} | TPA: {ep['ticks_per_apple']:6.1f} | "
                f"Triggers: {ep['loop_triggers_fired']:6,d} | {ep['death_reason']}",
                flush=True,
            )

    episodes = [by_seed[s] for s in _HOLDOUT_SEEDS]
    scores = [e["score"] for e in episodes]
    ticks = [e["ticks"] for e in episodes]
    tpas = [e["ticks_per_apple"] for e in episodes]
    triggers = [e["loop_triggers_fired"] for e in episodes]

    return {
        "strategy": strategy,
        "eval_seconds": round(time.perf_counter() - t0, 1),
        "mean": round(float(np.mean(scores)), 3),
        "min": int(min(scores)),
        "max": int(max(scores)),
        "mean_board_coverage_pct": round(float(np.mean([e["board_coverage_pct"] for e in episodes])), 2),
        "max_board_coverage_pct": round(float(max(e["board_coverage_pct"] for e in episodes)), 2),
        "mean_ticks": round(float(np.mean(ticks)), 1),
        "mean_tpa": round(float(np.mean(tpas)), 2),
        "mean_loop_triggers": round(float(np.mean(triggers)), 1),
        "wall_deaths": sum(1 for e in episodes if e["death_reason"] == "WALL_COLLISION"),
        "self_deaths": sum(1 for e in episodes if e["death_reason"] == "SELF_COLLISION"),
        "starvation_timeouts": sum(1 for e in episodes if e["death_reason"] == "NONE"),
        "wins": sum(1 for e in episodes if e["death_reason"] == "WIN"),
        "episodes": episodes,
    }


def main() -> None:
    args = parse_args()
    rcfg = load_v4_1_reward_config()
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
    print(f"Benchmarking loop-breakers on {args.model.name} with v4.1 RewardConfig: {rcfg}", flush=True)

    strat_a = run_strategy(args.model, "stochastic", args.stagnation_mult, reward_payload, args.workers)
    strat_b = run_strategy(args.model, "food_bfs", args.stagnation_mult, reward_payload, args.workers)

    v41_base: dict[str, Any] | None = None
    per_seed_comparison: list[dict[str, Any]] = []
    if _V4_1_SUMMARY_PATH.exists():
        v41_data = json.loads(_V4_1_SUMMARY_PATH.read_text(encoding="utf-8"))["v4_1_promoted_winner"]
        v41_eps = {e["seed"]: e for e in v41_data["episodes"]}
        v41_base = {
            "mean": v41_data["holdout_mean"],
            "min": v41_data["min_score"],
            "max": v41_data["max_score"],
            "mean_ticks": v41_data["mean_ticks"],
            "mean_tpa": v41_data["mean_ticks_per_apple"],
        }
        a_eps = {e["seed"]: e for e in strat_a["episodes"]}
        b_eps = {e["seed"]: e for e in strat_b["episodes"]}
        for s in _HOLDOUT_SEEDS:
            per_seed_comparison.append(
                {
                    "seed": s,
                    "v4_1_score": v41_eps[s]["score"],
                    "strat_a_score": a_eps[s]["score"],
                    "strat_a_delta": a_eps[s]["score"] - v41_eps[s]["score"],
                    "strat_b_score": b_eps[s]["score"],
                    "strat_b_delta": b_eps[s]["score"] - v41_eps[s]["score"],
                    "strat_a_reason": a_eps[s]["death_reason"],
                    "strat_b_reason": b_eps[s]["death_reason"],
                }
            )

    summary = {
        "model_path": str(args.model),
        "stagnation_multiplier": args.stagnation_mult,
        "v4_1_baseline": v41_base,
        "strategy_a_stochastic": strat_a,
        "strategy_b_food_bfs": strat_b,
        "per_seed_comparison": per_seed_comparison,
    }
    _OUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Loop-Breaker Comparison (Seeds 1001-1010) ===", flush=True)
    if v41_base:
        print(f"v4.1 Baseline      : mean={v41_base['mean']:.1f} | min={v41_base['min']} | max={v41_base['max']} | ticks={v41_base['mean_ticks']:,.1f}", flush=True)
    print(f"Strat A stochastic : mean={strat_a['mean']:.1f} | min={strat_a['min']} | max={strat_a['max']} | ticks={strat_a['mean_ticks']:,.1f} | W/S/NONE/WIN={strat_a['wall_deaths']}/{strat_a['self_deaths']}/{strat_a['starvation_timeouts']}/{strat_a['wins']}", flush=True)
    print(f"Strat B food_bfs   : mean={strat_b['mean']:.1f} | min={strat_b['min']} | max={strat_b['max']} | ticks={strat_b['mean_ticks']:,.1f} | W/S/NONE/WIN={strat_b['wall_deaths']}/{strat_b['self_deaths']}/{strat_b['starvation_timeouts']}/{strat_b['wins']}", flush=True)
    print(f"Saved summary -> {_OUT_SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
