"""Pure NumPy neural network inference matching SB3 MlpPolicy and v5 MultiInputPolicy."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _conv2d_nchw(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    stride: int = 1,
    padding: int = 1,
) -> np.ndarray:
    """Exact NCHW 2D convolution matching torch.nn.Conv2d using im2col + BLAS GEMM."""
    c_in, h_in, w_in = x.shape
    c_out, w_c_in, k_h, k_w = weight.shape
    if w_c_in != c_in:
        raise ValueError(f"Conv2d input channels mismatch: got {c_in}, expected {w_c_in}")

    if padding > 0:
        x_pad = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant")
    else:
        x_pad = x

    # sliding_window_view over spatial dims produces (c_in, h_win, w_win, k_h, k_w)
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, (k_h, k_w), axis=(1, 2))
    if stride > 1:
        windows = windows[:, ::stride, ::stride, :, :]

    _, h_out, w_out, _, _ = windows.shape
    # Reorder to (h_out * w_out, c_in * k_h * k_w) for matrix multiply with weight (c_out, c_in * k_h * k_w).
    col = windows.transpose(1, 2, 0, 3, 4).reshape(h_out * w_out, c_in * k_h * k_w)
    w_mat = weight.reshape(c_out, c_in * k_h * k_w)
    out = (col @ w_mat.T) + bias[None, :]
    return out.T.reshape(c_out, h_out, w_out).astype(np.float32, copy=False)


def _softmax_masked(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    masked = np.where(mask, logits, -1e9)
    shifted = masked - np.max(masked[mask])
    exp = np.where(mask, np.exp(shifted), 0.0)
    total = float(np.sum(exp))
    if total <= 0.0 or not np.isfinite(total):
        legal_count = float(np.sum(mask))
        return np.where(mask, 1.0 / max(1.0, legal_count), 0.0)
    return exp / total


class NumpyPolicyBank:
    """Loads compressed .npz policy weights and computes action logits in pure NumPy."""

    def __init__(self, models_path: Path) -> None:
        self.models_path = Path(models_path)
        if not self.models_path.exists():
            raise FileNotFoundError(
                f"Exported AI weights archive not found: {self.models_path}"
            )
        with np.load(self.models_path) as data:
            self._weights: dict[str, np.ndarray] = {
                key: np.asarray(data[key], dtype=np.float32) for key in data.files
            }

    def available_model_keys(self) -> set[str]:
        return {key.split("__", 1)[0] for key in self._weights}

    def _w(self, model_key: str, tensor_name: str) -> np.ndarray:
        return self._weights[f"{model_key}__{tensor_name}"]

    def _forward_mlp_policy(self, model_key: str, features: np.ndarray) -> np.ndarray:
        h1 = np.tanh(features @ self._w(model_key, "pi0_w").T + self._w(model_key, "pi0_b"))
        h2 = np.tanh(h1 @ self._w(model_key, "pi2_w").T + self._w(model_key, "pi2_b"))
        logits = h2 @ self._w(model_key, "action_w").T + self._w(model_key, "action_b")
        return logits.astype(np.float32, copy=False)

    def _forward_v5(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        grid = np.asarray(obs["grid"], dtype=np.float32)
        vec = np.asarray(obs["vec"], dtype=np.float32)

        x = _relu(_conv2d_nchw(grid, self._w("v5", "conv1_w"), self._w("v5", "conv1_b"), stride=1, padding=1))
        x = _relu(_conv2d_nchw(x, self._w("v5", "conv2_w"), self._w("v5", "conv2_b"), stride=2, padding=1))
        x = _relu(_conv2d_nchw(x, self._w("v5", "conv3_w"), self._w("v5", "conv3_b"), stride=2, padding=1))
        flat = x.reshape(-1)
        grid_latent = _relu(flat @ self._w("v5", "grid_fc_w").T + self._w("v5", "grid_fc_b"))
        vec_latent = _relu(vec @ self._w("v5", "vec_fc_w").T + self._w("v5", "vec_fc_b"))
        combined = np.concatenate((grid_latent, vec_latent), axis=0)
        return self._forward_mlp_policy("v5", combined)

    def compute_logits(
        self,
        model_key: str,
        obs: np.ndarray | dict[str, np.ndarray],
    ) -> np.ndarray:
        """Compute raw 3-action policy logits for [straight, right, left]."""
        if model_key == "v5":
            if not isinstance(obs, dict):
                raise TypeError("Model 'v5' requires Dict{'grid', 'vec'} observation")
            return self._forward_v5(obs)

        if isinstance(obs, dict):
            raise TypeError(f"Model {model_key!r} expects vector observation, got dict")
        return self._forward_mlp_policy(model_key, np.asarray(obs, dtype=np.float32))

    def predict(
        self,
        model_key: str,
        obs: np.ndarray | dict[str, np.ndarray],
        action_mask: np.ndarray | None = None,
        deterministic: bool = True,
        rng: np.random.Generator | None = None,
    ) -> int:
        """Select action in {0, 1, 2} respecting optional boolean action mask."""
        logits = self.compute_logits(model_key, obs)
        mask = (
            np.asarray(action_mask, dtype=bool)
            if action_mask is not None
            else np.array([True, True, True], dtype=bool)
        )
        if deterministic:
            masked_logits = np.where(mask, logits, -1e9)
            return int(np.argmax(masked_logits))

        probs = _softmax_masked(logits, mask)
        generator = rng if rng is not None else np.random.default_rng()
        return int(generator.choice(len(probs), p=probs))
