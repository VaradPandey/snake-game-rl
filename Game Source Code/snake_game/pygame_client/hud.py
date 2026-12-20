"""Top HUD bar rendering Score, High Score, and an interactive Restart button."""

from __future__ import annotations

import pygame

from snake_game.config import GameConfig
from snake_game.domain.components import GameSessionState
from snake_game.pygame_client.assets import SpriteAssets


class HudRenderer:
    """Draws the HUD bar and tracks Restart button geometry & visual states."""

    def __init__(self, config: GameConfig, assets: SpriteAssets) -> None:
        self._config = config
        self._assets = assets
        self._font = pygame.font.SysFont("segoeui,arial,sans-serif", 24, bold=True)
        self._small_font = pygame.font.SysFont("segoeui,arial,sans-serif", 20, bold=True)

        btn_w = 124
        btn_h = 40
        pad_x = config.theme.border_thickness
        btn_y = (config.theme.hud_height - btn_h) // 2
        self.restart_button_rect = pygame.Rect(
            config.window_width - pad_x - btn_w,
            btn_y,
            btn_w,
            btn_h,
        )
        self.restart_hovered: bool = False
        self.restart_pressed: bool = False

    def draw(self, screen: pygame.Surface, session: GameSessionState) -> None:
        theme = self._config.theme
        pad_x = theme.border_thickness
        center_y = theme.hud_height // 2

        # Current score with apple sprite.
        apple_rect = self._assets.hud_apple.get_rect(midleft=(pad_x, center_y))
        screen.blit(self._assets.hud_apple, apple_rect)

        score_surf = self._font.render(f"Score: {session.score}", True, theme.text_color)
        score_rect = score_surf.get_rect(midleft=(apple_rect.right + 10, center_y))
        screen.blit(score_surf, score_rect)

        # High score displayed cleanly beside score.
        high_surf = self._font.render(
            f"High Score: {session.high_score}", True, theme.muted_text_color
        )
        high_rect = high_surf.get_rect(midleft=(score_rect.right + 32, center_y))
        screen.blit(high_surf, high_rect)

        # Interactive Restart button.
        if self.restart_pressed:
            btn_color = theme.button_active_color
        elif self.restart_hovered:
            btn_color = theme.button_hover_color
        else:
            btn_color = theme.button_color

        pygame.draw.rect(screen, btn_color, self.restart_button_rect, border_radius=8)
        pygame.draw.rect(
            screen,
            theme.button_border_color,
            self.restart_button_rect,
            width=2,
            border_radius=8,
        )
        label = self._small_font.render("Restart", True, theme.text_color)
        screen.blit(label, label.get_rect(center=self.restart_button_rect.center))
