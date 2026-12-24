"""Shared UI state, speed conversion helpers, and overlay layout geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
import pygame

from snake_game.ai.modes import CONTROL_MODES
from snake_game.config import GameConfig

MIN_SLIDER_TPS = 1.0
MAX_SLIDER_TPS = 500.0
MIN_MANUAL_TPS = 0.5
MAX_MANUAL_TPS = 10000.0


def format_tps(tps: float) -> str:
    """Format ticks-per-second cleanly without trailing zeroes."""
    if abs(tps - round(tps)) < 1e-4:
        return str(int(round(tps)))
    return f"{tps:.2f}".rstrip("0").rstrip(".")


def tps_to_slider_ratio(tps: float) -> float:
    """Map ticks-per-second onto [0.0, 1.0] using a logarithmic curve."""
    clamped = max(MIN_SLIDER_TPS, min(MAX_SLIDER_TPS, float(tps)))
    return math.log(clamped / MIN_SLIDER_TPS) / math.log(MAX_SLIDER_TPS / MIN_SLIDER_TPS)


def slider_ratio_to_tps(ratio: float) -> float:
    """Map slider ratio [0.0, 1.0] back to smooth ticks-per-second values."""
    u = max(0.0, min(1.0, float(ratio)))
    raw = MIN_SLIDER_TPS * ((MAX_SLIDER_TPS / MIN_SLIDER_TPS) ** u)
    if raw < 10.0:
        return round(raw, 1)
    if raw < 50.0:
        return float(round(raw))
    return float(round(raw / 5.0) * 5)


@dataclass
class ClientUiState:
    """Mutable presentation-only UI state for Pause Menu, Speed, Modes, and Overlays."""

    paused: bool = False
    mode_dropdown_open: bool = False
    active_mode_id: str = "human"
    ticks_per_second: float = 6.0
    slider_dragging: bool = False
    speed_input_focused: bool = False
    speed_input_text: str = "6"
    speed_input_error: bool = False
    hover_id: str | None = None
    ai_triggers_fired: int = 0


@dataclass(frozen=True, slots=True)
class PauseMenuLayout:
    """Precomputed widget rectangles for the centered Pause Menu modal."""

    card_rect: pygame.Rect
    resume_button_rect: pygame.Rect
    restart_button_rect: pygame.Rect
    slider_track_rect: pygame.Rect
    slider_hit_rect: pygame.Rect
    speed_input_rect: pygame.Rect
    speed_apply_rect: pygame.Rect
    mode_item_rects: dict[str, pygame.Rect]


@dataclass(frozen=True, slots=True)
class GameOverLayout:
    """Precomputed widget rectangles for the Game Over / Victory scene card."""

    card_rect: pygame.Rect
    restart_button_rect: pygame.Rect


def compute_pause_menu_layout(config: GameConfig) -> PauseMenuLayout:
    """Compute crisp centered geometry for Pause Menu controls."""
    card_w = 540
    card_h = 548
    card_x = (config.window_width - card_w) // 2
    card_y = (
        config.theme.hud_height
        + (config.window_height - config.theme.hud_height - card_h) // 2
    )
    card_rect = pygame.Rect(card_x, card_y, card_w, card_h)

    pad = 28
    inner_w = card_w - 2 * pad
    content_x = card_x + pad

    slider_track_rect = pygame.Rect(content_x, card_y + 114, inner_w, 10)
    slider_hit_rect = pygame.Rect(content_x - 8, card_y + 98, inner_w + 16, 42)

    input_w = 148
    apply_w = 88
    input_y = card_y + 166
    speed_apply_rect = pygame.Rect(card_x + card_w - pad - apply_w, input_y, apply_w, 34)
    speed_input_rect = pygame.Rect(
        speed_apply_rect.x - 10 - input_w,
        input_y,
        input_w,
        34,
    )

    # Control mode section: Human full-width pill + 2-column grid for the 8 AI models.
    mode_top = card_y + 246
    mode_item_rects: dict[str, pygame.Rect] = {}
    human_mode = CONTROL_MODES[0]
    mode_item_rects[human_mode.id] = pygame.Rect(content_x, mode_top, inner_w, 36)

    ai_modes = CONTROL_MODES[1:]
    col_gap = 10
    row_gap = 8
    col_w = (inner_w - col_gap) // 2
    row_h = 34
    grid_top = mode_top + 46
    for idx, mode in enumerate(ai_modes):
        col = idx % 2
        row = idx // 2
        bx = content_x + col * (col_w + col_gap)
        by = grid_top + row * (row_h + row_gap)
        mode_item_rects[mode.id] = pygame.Rect(bx, by, col_w, row_h)

    btn_y = card_y + card_h - 58
    btn_w = (inner_w - 14) // 2
    resume_button_rect = pygame.Rect(content_x, btn_y, btn_w, 40)
    restart_button_rect = pygame.Rect(content_x + btn_w + 14, btn_y, btn_w, 40)

    return PauseMenuLayout(
        card_rect=card_rect,
        resume_button_rect=resume_button_rect,
        restart_button_rect=restart_button_rect,
        slider_track_rect=slider_track_rect,
        slider_hit_rect=slider_hit_rect,
        speed_input_rect=speed_input_rect,
        speed_apply_rect=speed_apply_rect,
        mode_item_rects=mode_item_rects,
    )


def compute_game_over_layout(config: GameConfig) -> GameOverLayout:
    """Compute centered Game Over / Victory card and clickable Restart button."""
    card_w = 420
    card_h = 286
    card_x = (config.window_width - card_w) // 2
    card_y = (
        config.theme.hud_height
        + (config.window_height - config.theme.hud_height - card_h) // 2
    )
    card_rect = pygame.Rect(card_x, card_y, card_w, card_h)
    restart_w = 190
    restart_h = 42
    restart_button_rect = pygame.Rect(
        card_rect.centerx - restart_w // 2,
        card_rect.bottom - 62,
        restart_w,
        restart_h,
    )
    return GameOverLayout(card_rect=card_rect, restart_button_rect=restart_button_rect)
