"""Watch a trained PPO or MaskablePPO agent play Snake in real time using pygame-ce."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO

from snake_env import SnakeEnv

_RL_DIR = Path(__file__).resolve().parent
_DEFAULT_MODEL_PATH = _RL_DIR / "models" / "ppo_snake_best"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch trained Snake RL agent.")
    parser.add_argument(
        "--model",
        type=Path,
        default=_DEFAULT_MODEL_PATH,
        help="Path to saved PPO / MaskablePPO model (without or with .zip).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=0,
        help="Number of episodes to watch (0 = run until window closed).",
    )
    parser.add_argument(
        "--maskable",
        action="store_true",
        help="Force loading with MaskablePPO (auto-detected from model zip by default).",
    )
    return parser.parse_args()


def _is_maskable_checkpoint(model_zip: Path) -> bool:
    try:
        with zipfile.ZipFile(model_zip, "r") as zf:
            if "data" in zf.namelist():
                meta = json.loads(zf.read("data").decode("utf-8"))
                policy_cls = str(meta.get("policy_class", ""))
                return "Maskable" in policy_cls
    except (OSError, zipfile.BadZipFile, ValueError):
        pass
    return False


def _infer_env_flags(obs_space: spaces.Space) -> tuple[bool, bool, bool]:
    """Infer (use_tail_bfs, use_food_bfs, use_cnn_grid) from loaded model observation space."""
    if isinstance(obs_space, spaces.Dict):
        vec_dim = int(obs_space["vec"].shape[0])
        return (vec_dim >= 38, vec_dim >= 41, True)
    vec_dim = int(obs_space.shape[0])
    return (vec_dim >= 38, vec_dim >= 41, False)


def main() -> None:
    args = parse_args()
    model_zip = args.model if args.model.suffix == ".zip" else Path(f"{args.model}.zip")
    if not model_zip.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_zip}. Run training first."
        )

    is_maskable = args.maskable or _is_maskable_checkpoint(model_zip)
    model = (
        MaskablePPO.load(str(args.model), device="cpu")
        if is_maskable
        else PPO.load(str(args.model), device="cpu")
    )
    use_tail_bfs, use_food_bfs, use_cnn_grid = _infer_env_flags(model.observation_space)
    env = SnakeEnv(
        render_mode="human",
        use_tail_bfs=use_tail_bfs,
        use_food_bfs=use_food_bfs,
        use_cnn_grid=use_cnn_grid,
    )

    episode = 0
    try:
        while args.episodes == 0 or episode < args.episodes:
            obs, info = env.reset()
            episode += 1
            done = False
            while not done and not env.user_quit_requested:
                if is_maskable:
                    action, _states = model.predict(
                        obs,
                        deterministic=True,
                        action_masks=env.action_masks(),
                    )
                else:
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
