"""Asset loading, sprite scaling, and fallback surfaces for Graphics/."""

from __future__ import annotations

from pathlib import Path
import pygame

_SNAKE_SPRITE_NAMES: tuple[str, ...] = (
    "head_up",
    "head_down",
    "head_left",
    "head_right",
    "tail_up",
    "tail_down",
    "tail_left",
    "tail_right",
    "body_horizontal",
    "body_vertical",
    "body_topleft",
    "body_topright",
    "body_bottomleft",
    "body_bottomright",
)


class SpriteAssets:
    """Loads Graphics/*.png sprites and scales them cleanly to tile_size."""

    def __init__(self, assets_dir: Path, tile_size: int, hud_icon_size: int = 24) -> None:
        self.assets_dir = assets_dir
        self.tile_size = tile_size
        self.hud_icon_size = hud_icon_size
        self.sprites: dict[str, pygame.Surface] = {}
        self.apple: pygame.Surface = self._load_scaled(
            "apple", tile_size, fallback_color=(215, 55, 45)
        )
        self.hud_apple: pygame.Surface = self._load_scaled(
            "apple", hud_icon_size, fallback_color=(215, 55, 45)
        )
        for name in _SNAKE_SPRITE_NAMES:
            self.sprites[name] = self._load_scaled(
                name, tile_size, fallback_color=(76, 118, 245)
            )

    def _load_scaled(
        self,
        stem: str,
        target_size: int,
        *,
        fallback_color: tuple[int, int, int],
    ) -> pygame.Surface:
        path = self.assets_dir / f"{stem}.png"
        if path.exists():
            raw = pygame.image.load(str(path))
            if pygame.display.get_surface() is not None:
                raw = raw.convert_alpha()
            if raw.get_size() == (target_size, target_size):
                return raw
            return pygame.transform.smoothscale(raw, (target_size, target_size))

        fallback = pygame.Surface((target_size, target_size), pygame.SRCALPHA)
        fallback.fill(fallback_color)
        return fallback
