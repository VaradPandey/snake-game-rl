"""Centralized configuration dataclasses for the Snake game."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys


def resolve_bundle_root() -> Path:
    """Return read-only asset root (PyInstaller _MEIPASS when frozen, else Game Source Code/)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        return Path(meipass)
    return Path(__file__).resolve().parent.parent


def resolve_user_data_dir() -> Path:
    """Return writable data root (executable directory when frozen, else Game Source Code/)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class GridConfig:
    """Logical playfield dimensions and initial snake settings."""

    width: int = 32
    height: int = 32
    initial_length: int = 3


@dataclass(frozen=True, slots=True)
class TimingConfig:
    """Simulation tick rate and display refresh rate."""

    ticks_per_second: float = 6.0
    render_fps: int = 120
    max_frame_seconds: float = 0.25


@dataclass(frozen=True, slots=True)
class ThemeConfig:
    """Visual dimensions, palette, and UI colors."""

    tile_size: int = 26
    border_thickness: int = 20
    hud_height: int = 64
    light_tile_color: tuple[int, int, int] = (170, 215, 81)
    dark_tile_color: tuple[int, int, int] = (162, 209, 73)
    border_color: tuple[int, int, int] = (87, 138, 52)
    border_inner_trim_color: tuple[int, int, int] = (72, 117, 42)
    hud_bg_color: tuple[int, int, int] = (74, 117, 44)
    hud_divider_color: tuple[int, int, int] = (60, 96, 35)
    button_color: tuple[int, int, int] = (102, 158, 61)
    button_hover_color: tuple[int, int, int] = (122, 184, 74)
    button_active_color: tuple[int, int, int] = (84, 132, 48)
    button_border_color: tuple[int, int, int] = (214, 238, 198)
    text_color: tuple[int, int, int] = (248, 252, 244)
    muted_text_color: tuple[int, int, int] = (214, 232, 204)
    overlay_bg_color: tuple[int, int, int, int] = (22, 38, 14, 175)
    overlay_card_color: tuple[int, int, int] = (58, 94, 34)


@dataclass(frozen=True, slots=True)
class GameConfig:
    """Root application configuration composed of decoupled sub-configs."""

    title: str = "Classic Snake (32x32)"
    grid: GridConfig = field(default_factory=GridConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    theme: ThemeConfig = field(default_factory=ThemeConfig)
    assets_dir: Path = field(
        default_factory=lambda: resolve_bundle_root() / "Graphics"
    )
    ai_models_path: Path = field(
        default_factory=lambda: resolve_bundle_root() / "assets" / "ai_models.npz"
    )
    highscore_path: Path = field(
        default_factory=lambda: resolve_user_data_dir() / "highscore.json"
    )
    seed: int | None = None

    @property
    def board_pixel_width(self) -> int:
        return self.grid.width * self.theme.tile_size

    @property
    def board_pixel_height(self) -> int:
        return self.grid.height * self.theme.tile_size

    @property
    def window_width(self) -> int:
        return self.board_pixel_width + 2 * self.theme.border_thickness

    @property
    def window_height(self) -> int:
        return (
            self.theme.hud_height
            + self.board_pixel_height
            + 2 * self.theme.border_thickness
        )
