"""Export all trained SB3 / sb3-contrib Snake PPO checkpoints to a compact pure-NumPy archive.

This avoids bundling multi-GB PyTorch/CUDA runtimes inside the standalone game executable while
preserving bit-accurate floating-point policy inference.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3 import PPO

_ROOT_DIR = Path(__file__).resolve().parent.parent.parent
_RL_MODELS_DIR = _ROOT_DIR / "RL" / "models"
_OUT_PATH = Path(__file__).resolve().parent.parent / "assets" / "ai_models.npz"

MODEL_SPECS: list[tuple[str, Path, bool]] = [
    ("v1", _RL_MODELS_DIR / "ppo_snake.zip", False),
    ("v2_untuned", _RL_MODELS_DIR / "ppo_snake_v2.zip", False),
    ("v2_rand06", _RL_MODELS_DIR / "ppo_snake_best.zip", False),
    ("v3", _RL_MODELS_DIR / "ppo_snake_v3.zip", False),
    ("v4", _RL_MODELS_DIR / "ppo_snake_v4.zip", True),
    ("v4_1", _RL_MODELS_DIR / "ppo_snake_v4_1.zip", True),
    ("v5", _RL_MODELS_DIR / "ppo_snake_v5.zip", True),
]


def _load_model(path: Path, is_maskable: bool) -> Any:
    cls = MaskablePPO if is_maskable else PPO
    return cls.load(path, device="cpu")


def export_all_models(out_path: Path = _OUT_PATH) -> dict[str, np.ndarray]:
    """Extract policy weights from all RL checkpoints into a single compressed .npz file."""
    arrays: dict[str, np.ndarray] = {}

    for model_id, zip_path, is_maskable in MODEL_SPECS:
        if not zip_path.exists():
            raise FileNotFoundError(f"Missing checkpoint for {model_id}: {zip_path}")

        model = _load_model(zip_path, is_maskable)
        state_dict = model.policy.state_dict()

        if model_id == "v5":
            required = {
                "conv1_w": "features_extractor.grid_net.0.0.weight",
                "conv1_b": "features_extractor.grid_net.0.0.bias",
                "conv2_w": "features_extractor.grid_net.0.2.weight",
                "conv2_b": "features_extractor.grid_net.0.2.bias",
                "conv3_w": "features_extractor.grid_net.0.4.weight",
                "conv3_b": "features_extractor.grid_net.0.4.bias",
                "grid_fc_w": "features_extractor.grid_net.1.weight",
                "grid_fc_b": "features_extractor.grid_net.1.bias",
                "vec_fc_w": "features_extractor.vec_net.0.weight",
                "vec_fc_b": "features_extractor.vec_net.0.bias",
                "pi0_w": "mlp_extractor.policy_net.0.weight",
                "pi0_b": "mlp_extractor.policy_net.0.bias",
                "pi2_w": "mlp_extractor.policy_net.2.weight",
                "pi2_b": "mlp_extractor.policy_net.2.bias",
                "action_w": "action_net.weight",
                "action_b": "action_net.bias",
            }
        else:
            required = {
                "pi0_w": "mlp_extractor.policy_net.0.weight",
                "pi0_b": "mlp_extractor.policy_net.0.bias",
                "pi2_w": "mlp_extractor.policy_net.2.weight",
                "pi2_b": "mlp_extractor.policy_net.2.bias",
                "action_w": "action_net.weight",
                "action_b": "action_net.bias",
            }

        for alias, tensor_key in required.items():
            if tensor_key not in state_dict:
                raise KeyError(
                    f"Model {model_id} missing expected key {tensor_key!r}; found {list(state_dict)}"
                )
            arrays[f"{model_id}__{alias}"] = (
                state_dict[tensor_key].detach().cpu().numpy().astype(np.float32)
            )

        print(f"Exported {model_id:<12} from {zip_path.name}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"Saved {len(arrays)} tensors -> {out_path} ({size_kb:.1f} KiB)")
    return arrays


if __name__ == "__main__":
    export_all_models()
    sys.exit(0)
