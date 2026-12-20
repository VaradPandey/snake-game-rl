"""Procedural background generator for alternating green tiles and darker border."""

from __future__ import annotations

import pygame

from snake_game.config import GameConfig


def build_background_surface(config: GameConfig) -> pygame.Surface:
    """Render the HUD bar, darker green border, and 64x64 alternating green checkerboard."""
    theme = config.theme
    surface = pygame.Surface((config.window_width, config.window_height))
    if pygame.display.get_surface() is not None:
        surface = surface.convert()

    # Fill outer border area with the even darker shade of green.
    surface.fill(theme.border_color)

    # Top HUD strip and subtle separator line.
    hud_rect = pygame.Rect(0, 0, config.window_width, theme.hud_height)
    pygame.draw.rect(surface, theme.hud_bg_color, hud_rect)
    pygame.draw.line(
        surface,
        theme.hud_divider_color,
        (0, theme.hud_height - 2),
        (config.window_width, theme.hud_height - 2),
        width=2,
    )

    board_x = theme.border_thickness
    board_y = theme.hud_height + theme.border_thickness
    board_w = config.board_pixel_width
    board_h = config.board_pixel_height

    # Subtle inner border trim framing the 64x64 playfield.
    trim_rect = pygame.Rect(board_x - 2, board_y - 2, board_w + 4, board_h + 4)
    pygame.draw.rect(surface, theme.border_inner_trim_color, trim_rect)

    # Fill playfield base with light green, then paint alternating darker green tiles.
    board_rect = pygame.Rect(board_x, board_y, board_w, board_h)
    pygame.draw.rect(surface, theme.light_tile_color, board_rect)

    tile = theme.tile_size
    dark = theme.dark_tile_color
    for row in range(config.grid.height):
        y_px = board_y + row * tile
        start_col = 1 if row % 2 == 0 else 0
        for col in range(start_col, config.grid.width, 2):
            x_px = board_x + col * tile
            pygame.draw.rect(surface, dark, (x_px, y_px, tile, tile))

    return surface
