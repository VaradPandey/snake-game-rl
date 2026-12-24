"""Top HUD bar renderer with score, high score, Mode selector, Pause, and Restart buttons."""

from __future__ import annotations

import pygame

from snake_game.ai.modes import CONTROL_MODES, get_control_mode
from snake_game.config import GameConfig
from snake_game.domain.components import GameSessionState
from snake_game.pygame_client.assets import SpriteAssets
from snake_game.pygame_client.ui_state import ClientUiState, format_tps


_ACCENT_GOLD = (242, 201, 76)


class HudRenderer:
    """Renders HUD bar and tracks clickable bounds for Mode, Pause, and Restart controls."""

    def __init__(self, config: GameConfig, assets: SpriteAssets) -> None:
        self._config = config
        self._assets = assets
        self._font_label = pygame.font.SysFont("segoeui", 18, bold=True)
        self._font_value = pygame.font.SysFont("segoeui", 22, bold=True)
        self._font_btn = pygame.font.SysFont("segoeui", 15, bold=True)
        self._font_small = pygame.font.SysFont("segoeui", 13, bold=False)

        hud_h = config.theme.hud_height
        btn_h = 38
        btn_y = (hud_h - btn_h) // 2

        restart_w = 96
        pause_w = 98
        mode_w = 188

        self.restart_button_rect = pygame.Rect(
            config.window_width - 16 - restart_w,
            btn_y,
            restart_w,
            btn_h,
        )
        self.pause_button_rect = pygame.Rect(
            self.restart_button_rect.x - 8 - pause_w,
            btn_y,
            pause_w,
            btn_h,
        )
        self.mode_button_rect = pygame.Rect(
            self.pause_button_rect.x - 10 - mode_w,
            btn_y,
            mode_w,
            btn_h,
        )

        drop_w = 276
        item_h = 34
        drop_x = max(12, self.mode_button_rect.right - drop_w)
        drop_y = hud_h + 4
        self.mode_dropdown_rect = pygame.Rect(
            drop_x,
            drop_y,
            drop_w,
            len(CONTROL_MODES) * item_h + 10,
        )
        self.mode_dropdown_item_rects: dict[str, pygame.Rect] = {
            mode.id: pygame.Rect(drop_x + 6, drop_y + 5 + idx * item_h, drop_w - 12, item_h - 2)
            for idx, mode in enumerate(CONTROL_MODES)
        }

    def render(
        self,
        surface: pygame.Surface,
        session: GameSessionState,
        restart_hovered: bool = False,
        ui_state: ClientUiState | None = None,
    ) -> None:
        theme = self._config.theme
        hud_rect = pygame.Rect(0, 0, self._config.window_width, theme.hud_height)
        pygame.draw.rect(surface, theme.hud_bg_color, hud_rect)
        pygame.draw.line(
            surface,
            theme.hud_divider_color,
            (0, theme.hud_height - 1),
            (self._config.window_width, theme.hud_height - 1),
            2,
        )

        # Left side: Apple icon + Score + Best + live speed pill.
        apple_rect = self._assets.hud_apple.get_rect(
            midleft=(16, theme.hud_height // 2)
        )
        surface.blit(self._assets.hud_apple, apple_rect)

        score_label = self._font_label.render("Score", True, theme.muted_text_color)
        score_value = self._font_value.render(str(session.score), True, theme.text_color)
        surface.blit(score_label, (apple_rect.right + 8, 18))
        surface.blit(score_value, (apple_rect.right + 62, 15))

        hi_x = apple_rect.right + 126
        hi_label = self._font_label.render("Best", True, theme.muted_text_color)
        hi_value = self._font_value.render(str(session.high_score), True, _ACCENT_GOLD)
        surface.blit(hi_label, (hi_x, 18))
        surface.blit(hi_value, (hi_x + 44, 15))

        if ui_state is not None:
            spd_text = self._font_small.render(
                f"{format_tps(ui_state.ticks_per_second)} t/s",
                True,
                theme.muted_text_color,
            )
            surface.blit(spd_text, (hi_x + 114, 23))

        # Mode Selector Button.
        active_mode = get_control_mode(ui_state.active_mode_id if ui_state else "human")
        mode_hovered = ui_state is not None and (
            ui_state.hover_id == "mode_btn" or ui_state.mode_dropdown_open
        )
        mode_bg = (58, 118, 60) if active_mode.is_ai else theme.button_color
        if mode_hovered:
            mode_bg = (74, 146, 76) if active_mode.is_ai else theme.button_hover_color
        self._draw_button(
            surface,
            self.mode_button_rect,
            f"{active_mode.short_label}  v",
            mode_bg,
            _ACCENT_GOLD if active_mode.is_ai else theme.button_border_color,
            theme.text_color,
        )

        # Pause / Resume Button directly next to Restart.
        is_paused = ui_state.paused if ui_state is not None else False
        pause_hovered = ui_state is not None and ui_state.hover_id == "pause"
        if is_paused:
            pause_bg = (212, 162, 34) if pause_hovered else (188, 140, 26)
            pause_text = "Resume (P)"
            pause_fg = (24, 32, 16)
        else:
            pause_bg = theme.button_hover_color if pause_hovered else theme.button_color
            pause_text = "Pause (P)"
            pause_fg = theme.text_color
        self._draw_button(
            surface,
            self.pause_button_rect,
            pause_text,
            pause_bg,
            theme.button_border_color,
            pause_fg,
        )

        # Restart Button on far right.
        is_restart_hovered = restart_hovered or (
            ui_state is not None and ui_state.hover_id == "restart"
        )
        restart_bg = theme.button_hover_color if is_restart_hovered else theme.button_color
        self._draw_button(
            surface,
            self.restart_button_rect,
            "Restart",
            restart_bg,
            theme.button_border_color,
            theme.text_color,
        )

    def render_mode_dropdown(
        self,
        surface: pygame.Surface,
        ui_state: ClientUiState,
    ) -> None:
        """Render the floating Mode / AI Version dropdown above the board when open."""
        if not ui_state.mode_dropdown_open:
            return
        theme = self._config.theme
        pygame.draw.rect(surface, (20, 44, 18), self.mode_dropdown_rect, border_radius=10)
        pygame.draw.rect(surface, theme.button_border_color, self.mode_dropdown_rect, width=2, border_radius=10)

        for mode in CONTROL_MODES:
            rect = self.mode_dropdown_item_rects[mode.id]
            selected = ui_state.active_mode_id == mode.id
            hovered = ui_state.hover_id == f"drop:{mode.id}"

            if selected:
                bg = (68, 138, 62)
            elif hovered:
                bg = (46, 94, 42)
            else:
                bg = (26, 56, 24)

            pygame.draw.rect(surface, bg, rect, border_radius=6)
            if selected:
                pygame.draw.rect(surface, _ACCENT_GOLD, rect, width=1, border_radius=6)

            fg = _ACCENT_GOLD if selected else theme.text_color
            label_surf = self._font_btn.render(mode.label, True, fg)
            surface.blit(label_surf, label_surf.get_rect(midleft=(rect.x + 10, rect.centery)))

    def _draw_button(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        text: str,
        bg_color: tuple[int, int, int],
        border_color: tuple[int, int, int],
        text_color: tuple[int, int, int],
    ) -> None:
        pygame.draw.rect(surface, bg_color, rect, border_radius=8)
        pygame.draw.rect(surface, border_color, rect, width=2, border_radius=8)
        txt = self._font_btn.render(text, True, text_color)
        surface.blit(txt, txt.get_rect(center=rect.center))
