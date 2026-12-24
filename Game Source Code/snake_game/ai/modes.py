"""Registry of playable Human and AI control modes for the Snake application."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ObsKind = Literal["none", "v1_11", "vec", "dict"]


@dataclass(frozen=True, slots=True)
class ControlModeSpec:
    """Metadata describing either Human WASD play or a trained RL policy."""

    id: str
    label: str
    short_label: str
    is_ai: bool
    model_key: str | None = None
    obs_kind: ObsKind = "none"
    use_tail_bfs: bool = False
    use_food_bfs: bool = False
    use_cnn_grid: bool = False
    is_maskable: bool = False
    loop_breaker: bool = False
    summary: str = ""


CONTROL_MODES: tuple[ControlModeSpec, ...] = (
    ControlModeSpec(
        id="human",
        label="User Mode (WASD)",
        short_label="User (WASD)",
        is_ai=False,
        obs_kind="none",
        summary="Manual keyboard play with WASD controls",
    ),
    ControlModeSpec(
        id="v4_1_lb",
        label="AI v4.1 + Loop Breaker",
        short_label="AI v4.1+LB",
        is_ai=True,
        model_key="v4_1",
        obs_kind="vec",
        use_tail_bfs=True,
        use_food_bfs=True,
        is_maskable=True,
        loop_breaker=True,
        summary="Champion policy: 41-dim Food-BFS + MaskablePPO + Loop Breaker",
    ),
    ControlModeSpec(
        id="v4_1",
        label="AI v4.1 (Food BFS)",
        short_label="AI v4.1",
        is_ai=True,
        model_key="v4_1",
        obs_kind="vec",
        use_tail_bfs=True,
        use_food_bfs=True,
        is_maskable=True,
        summary="41-dim Food shortest-path BFS + MaskablePPO",
    ),
    ControlModeSpec(
        id="v4",
        label="AI v4 (MaskablePPO)",
        short_label="AI v4",
        is_ai=True,
        model_key="v4",
        obs_kind="vec",
        use_tail_bfs=True,
        is_maskable=True,
        summary="38-dim Tail-BFS + hard action masking",
    ),
    ControlModeSpec(
        id="v5",
        label="AI v5 (MultiInput CNN)",
        short_label="AI v5 CNN",
        is_ai=True,
        model_key="v5",
        obs_kind="dict",
        use_tail_bfs=True,
        use_food_bfs=True,
        use_cnn_grid=True,
        is_maskable=True,
        summary="3x32x32 CNN grid + 41-dim vector MaskablePPO",
    ),
    ControlModeSpec(
        id="v3",
        label="AI v3 (Tail BFS)",
        short_label="AI v3",
        is_ai=True,
        model_key="v3",
        obs_kind="vec",
        use_tail_bfs=True,
        summary="38-dim Tail-reachability BFS + PPO",
    ),
    ControlModeSpec(
        id="v2_rand06",
        label="AI v2 Tuned (rand_06)",
        short_label="AI v2 Tuned",
        is_ai=True,
        model_key="v2_rand06",
        obs_kind="vec",
        summary="35-dim Raycast + Flood-fill + CV-tuned rewards",
    ),
    ControlModeSpec(
        id="v2_untuned",
        label="AI v2 (Raycast + Flood)",
        short_label="AI v2",
        is_ai=True,
        model_key="v2_untuned",
        obs_kind="vec",
        summary="35-dim Raycast + Flood-fill baseline",
    ),
    ControlModeSpec(
        id="v1",
        label="AI v1 (11-dim Classic)",
        short_label="AI v1",
        is_ai=True,
        model_key="v1",
        obs_kind="v1_11",
        summary="11-dim danger + direction + food flags",
    ),
)

_MODE_BY_ID: dict[str, ControlModeSpec] = {mode.id: mode for mode in CONTROL_MODES}


def get_control_mode(mode_id: str) -> ControlModeSpec:
    """Resolve a ControlModeSpec by identifier, raising KeyError for unknown modes."""
    if mode_id not in _MODE_BY_ID:
        valid = ", ".join(_MODE_BY_ID)
        raise KeyError(f"Unknown control mode {mode_id!r}; expected one of: {valid}")
    return _MODE_BY_ID[mode_id]
