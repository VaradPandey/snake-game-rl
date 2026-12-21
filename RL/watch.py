"""Watch the trained PPO agent play Snake in real time using pygame-ce."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from snake_env import SnakeEnv

_RL_DIR = Path(__file__).resolve().parent
_DEFAULT_MODEL_PATH = _RL_DIR / "models" / "ppo_snake_best"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch trained PPO Snake agent.")
    parser.add_argument(
        "--model",
        type=Path,
        default=_DEFAULT_MODEL_PATH,
        help="Path to saved SB3 PPO model (without or with .zip).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=0,
        help="Number of episodes to watch (0 = run until window closed).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_zip = args.model if args.model.suffix == ".zip" else Path(f"{args.model}.zip")
    if not model_zip.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_zip}. Run train.py first."
        )

    model = PPO.load(str(args.model), device="cpu")
    use_tail_bfs = model.observation_space.shape == (38,)
    env = SnakeEnv(render_mode="human", use_tail_bfs=use_tail_bfs)

    episode = 0
    try:
        while args.episodes == 0 or episode < args.episodes:
            obs, info = env.reset()
            episode += 1
            done = False
            while not done and not env.user_quit_requested:
                action, _states = model.predict(obs, deterministic=True)
                obs, _reward, terminated, truncated, info = env.step(int(action))
                done = terminated or truncated

            if env.user_quit_requested:
                break
            print(
                f"Episode {episode} finished | Score: {info['score']} | "
                f"Length: {info['snake_length']} | Reason: {info['death_reason']}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
