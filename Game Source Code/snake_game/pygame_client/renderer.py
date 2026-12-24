"""Main Pygame renderer for Snake board, HUD, Pause Menu, Game Over scene, and dropdowns."""

from __future__ import annotations

import pygame

from snake_game.ai.modes import CONTROL_MODES, get_control_mode
from snake_game.config import GameConfig
from snake_game.domain.components import FoodItem, GameSessionState, SnakeBody
from snake_game.domain.types import DeathReason, Direction, GamePhase, GridPos
from snake_game.pygame_client.assets import SpriteAssets
from snake_game.pygame_client.hud import HudRenderer
from snake_game.pygame_client.ui_state import (
    ClientUiState,
    GameOverLayout,
    PauseMenuLayout,
    compute_game_over_layout,
    compute_pause_menu_layout,
    format_tps,
    tps_to_slider_ratio,
)

_CARD_BG = (22, 46, 20, 238)
_BACKDROP_RGBA = (10, 22, 8, 165)
_ACCENT_GOLD = (242, 201, 76)


def select_segment_sprite_key(
    idx: int,
    segments: list[GridPos],
    head_direction: Direction,
) -> str:
    """Resolve the sprite dictionary key in SpriteAssets.sprites for segment idx."""
    count = len(segments)
    seg = segments[idx]
    if idx == 0:
        direction = (
            _direction_between(segments[1], seg) if count > 1 else head_direction
        )
        return f"head_{direction.name.lower()}"

    if idx == count - 1:
        tail_dir = _direction_between(segments[idx - 1], seg)
        return f"tail_{tail_dir.name.lower()}"

    prev_rel = (segments[idx - 1].x - seg.x, segments[idx - 1].y - seg.y)
    next_rel = (segments[idx + 1].x - seg.x, segments[idx + 1].y - seg.y)
    if prev_rel[0] == next_rel[0]:
        return "body_vertical"
    if prev_rel[1] == next_rel[1]:
        return "body_horizontal"

    pair = frozenset((prev_rel, next_rel))
    if pair == frozenset(((0, -1), (1, 0))):
        return "body_topright"
    if pair == frozenset(((0, -1), (-1, 0))):
        return "body_topleft"
    if pair == frozenset(((0, 1), (1, 0))):
        return "body_bottomright"
    return "body_bottomleft"


def _direction_between(src: GridPos, dst: GridPos) -> Direction:
    dx = dst.x - src.x
    dy = dst.y - src.y
    if dx > 0:
        return Direction.RIGHT
    if dx < 0:
        return Direction.LEFT
    if dy > 0:
        return Direction.DOWN
    return Direction.UP


class PygameRenderer:
    """Renders gameplay sprites alongside Game Over, Pause Menu, and Mode UI overlays."""

    def __init__(
        self,
        config: GameConfig,
        background: pygame.Surface,
        assets: SpriteAssets,
        hud: HudRenderer,
    ) -> None:
        self._config = config
        self._background = background
        self._assets = assets
        self._hud = hud
        self.pause_layout: PauseMenuLayout = compute_pause_menu_layout(config)
        self.game_over_layout: GameOverLayout = compute_game_over_layout(config)

        self._font_title = pygame.font.SysFont("segoeui", 30, bold=True)
        self._font_section = pygame.font.SysFont("segoeui", 16, bold=True)
        self._font_body = pygame.font.SysFont("segoeui", 15, bold=False)
        self._font_body_bold = pygame.font.SysFont("segoeui", 16, bold=True)
        self._font_small = pygame.font.SysFont("segoeui", 13, bold=False)

    def render(
        self,
        surface: pygame.Surface,
        session: GameSessionState,
        snake: SnakeBody,
        foods: list[FoodItem],
        restart_hovered: bool = False,
        ui_state: ClientUiState | None = None,
    ) -> None:
        surface.blit(self._background, (0, 0))
        self._hud.render(surface, session, restart_hovered=restart_hovered, ui_state=ui_state)

        for food in foods:
            self._draw_tile(surface, self._assets.apple, food.position)

        self._draw_snake(surface, snake)

        if ui_state is not None and ui_state.paused:
            self._draw_pause_menu(surface, ui_state)
        elif session.phase is GamePhase.READY:
            self._draw_ready_banner(surface, ui_state)
        elif session.phase in (GamePhase.GAME_OVER, GamePhase.WON):
            self._draw_end_overlay(surface, session, ui_state)

        if ui_state is not None and ui_state.mode_dropdown_open:
            self._hud.render_mode_dropdown(surface, ui_state)

    def _tile_top_left(self, pos: GridPos) -> tuple[int, int]:
        theme = self._config.theme
        return (
            theme.border_thickness + pos.x * theme.tile_size,
            theme.hud_height + theme.border_thickness + pos.y * theme.tile_size,
        )

    def _draw_tile(self, surface: pygame.Surface, sprite: pygame.Surface, pos: GridPos) -> None:
        surface.blit(sprite, self._tile_top_left(pos))

    def _draw_snake(self, surface: pygame.Surface, snake: SnakeBody) -> None:
        segments = list(snake.segments)
        for idx, seg in enumerate(segments):
            sprite_key = select_segment_sprite_key(idx, segments, snake.direction)
            self._draw_tile(surface, self._assets.sprites[sprite_key], seg)

    def _draw_ready_banner(
        self,
        surface: pygame.Surface,
        ui_state: ClientUiState | None,
    ) -> None:
        theme = self._config.theme
        mode = get_control_mode(ui_state.active_mode_id if ui_state else "human")
        msg = (
            f"Starting {mode.short_label}..."
            if mode.is_ai
            else "Press W A S D to Start  |  P to Pause"
        )
        banner = pygame.Surface((390, 44), pygame.SRCALPHA)
        banner.fill((20, 42, 18, 215))
        rect = banner.get_rect(
            center=(self._config.window_width // 2, theme.hud_height + 44)
        )
        surface.blit(banner, rect)
        pygame.draw.rect(surface, theme.button_border_color, rect, width=2, border_radius=10)
        text = self._font_section.render(msg, True, theme.text_color)
        surface.blit(text, text.get_rect(center=rect.center))

    def _draw_end_overlay(
        self,
        surface: pygame.Surface,
        session: GameSessionState,
        ui_state: ClientUiState | None,
    ) -> None:
        theme = self._config.theme
        layout = self.game_over_layout

        backdrop = pygame.Surface((self._config.window_width, self._config.window_height - theme.hud_height), pygame.SRCALPHA)
        backdrop.fill((10, 22, 8, 130))
        surface.blit(backdrop, (0, theme.hud_height))

        card = pygame.Surface(layout.card_rect.size, pygame.SRCALPHA)
        card.fill(_CARD_BG)
        surface.blit(card, layout.card_rect.topleft)

        is_win = session.phase is GamePhase.WON
        title_text = "VICTORY! BOARD CLEARED" if is_win else "GAME OVER"
        title_color = _ACCENT_GOLD if is_win else (246, 118, 110)
        border_color = _ACCENT_GOLD if is_win else (216, 94, 86)
        pygame.draw.rect(surface, border_color, layout.card_rect, width=2, border_radius=14)

        if is_win:
            reason_str = "Reason: Filled the entire 32x32 board!"
        elif session.death_reason is DeathReason.WALL_COLLISION:
            reason_str = "Reason: Hit the Border Wall"
        elif session.death_reason is DeathReason.SELF_COLLISION:
            reason_str = "Reason: Bit Own Tail"
        else:
            reason_str = f"Reason: {session.death_reason.name}"

        mode = get_control_mode(ui_state.active_mode_id if ui_state else "human")

        t_surf = self._font_title.render(title_text, True, title_color)
        surface.blit(t_surf, t_surf.get_rect(center=(layout.card_rect.centerx, layout.card_rect.y + 38)))

        r_surf = self._font_body_bold.render(reason_str, True, theme.text_color)
        surface.blit(r_surf, r_surf.get_rect(center=(layout.card_rect.centerx, layout.card_rect.y + 78)))

        stats_box = pygame.Rect(layout.card_rect.x + 28, layout.card_rect.y + 104, layout.card_rect.width - 56, 86)
        pygame.draw.rect(surface, (16, 35, 15), stats_box, border_radius=10)
        pygame.draw.rect(surface, (58, 102, 54), stats_box, width=1, border_radius=10)

        col_l = stats_box.x + stats_box.width // 4
        col_r = stats_box.x + (3 * stats_box.width) // 4
        lbl_s = self._font_small.render("CURRENT SCORE", True, theme.muted_text_color)
        val_s = self._font_title.render(str(session.score), True, theme.text_color)
        lbl_h = self._font_small.render("HIGH SCORE", True, theme.muted_text_color)
        val_h = self._font_title.render(str(session.high_score), True, _ACCENT_GOLD)
        surface.blit(lbl_s, lbl_s.get_rect(center=(col_l, stats_box.y + 22)))
        surface.blit(val_s, val_s.get_rect(center=(col_l, stats_box.y + 52)))
        surface.blit(lbl_h, lbl_h.get_rect(center=(col_r, stats_box.y + 22)))
        surface.blit(val_h, val_h.get_rect(center=(col_r, stats_box.y + 52)))

        mode_surf = self._font_small.render(
            f"Mode: {mode.label}  |  Press R or Enter to Restart",
            True,
            theme.muted_text_color,
        )
        surface.blit(mode_surf, mode_surf.get_rect(center=(layout.card_rect.centerx, layout.card_rect.y + 206)))

        hovered = ui_state is not None and ui_state.hover_id == "gameover_restart"
        btn_bg = (84, 156, 74) if hovered else (62, 126, 56)
        pygame.draw.rect(surface, btn_bg, layout.restart_button_rect, border_radius=9)
        pygame.draw.rect(surface, _ACCENT_GOLD, layout.restart_button_rect, width=2, border_radius=9)
        btn_txt = self._font_body_bold.render("Play Again / Restart", True, theme.text_color)
        surface.blit(btn_txt, btn_txt.get_rect(center=layout.restart_button_rect.center))

    def _draw_pause_menu(self, surface: pygame.Surface, ui_state: ClientUiState) -> None:
        theme = self._config.theme
        layout = self.pause_layout

        backdrop = pygame.Surface(
            (self._config.window_width, self._config.window_height - theme.hud_height),
            pygame.SRCALPHA,
        )
        backdrop.fill(_BACKDROP_RGBA)
        surface.blit(backdrop, (0, theme.hud_height))

        card = pygame.Surface(layout.card_rect.size, pygame.SRCALPHA)
        card.fill(_CARD_BG)
        surface.blit(card, layout.card_rect.topleft)
        pygame.draw.rect(surface, theme.button_border_color, layout.card_rect, width=2, border_radius=14)

        title = self._font_title.render("PAUSED", True, _ACCENT_GOLD)
        surface.blit(title, (layout.card_rect.x + 28, layout.card_rect.y + 20))
        sub = self._font_small.render(
            "Adjust speed, switch Human/AI mode (restarts run), or resume",
            True,
            theme.muted_text_color,
        )
        surface.blit(sub, (layout.card_rect.x + 28, layout.card_rect.y + 56))

        # Section 1: Snake Speed Slider
        sec_spd = self._font_section.render(
            f"Snake Speed: {format_tps(ui_state.ticks_per_second)} ticks/sec",
            True,
            theme.text_color,
        )
        surface.blit(sec_spd, (layout.card_rect.x + 28, layout.card_rect.y + 84))

        track = layout.slider_track_rect
        ratio = tps_to_slider_ratio(ui_state.ticks_per_second)
        fill_w = max(0, min(track.width, int(round(ratio * track.width))))

        pygame.draw.rect(surface, (42, 74, 38), track, border_radius=5)
        if fill_w > 0:
            pygame.draw.rect(
                surface,
                _ACCENT_GOLD,
                pygame.Rect(track.x, track.y, fill_w, track.height),
                border_radius=5,
            )
        knob_x = track.x + fill_w
        knob_color = (255, 224, 110) if (ui_state.slider_dragging or ui_state.hover_id == "speed_slider") else theme.text_color
        pygame.draw.circle(surface, knob_color, (knob_x, track.centery), 10)
        pygame.draw.circle(surface, (28, 56, 24), (knob_x, track.centery), 10, width=2)

        lbl_slow = self._font_small.render("Very Slow (1)", True, theme.muted_text_color)
        lbl_fast = self._font_small.render("Very Fast (500+)", True, theme.muted_text_color)
        surface.blit(lbl_slow, (track.x, track.bottom + 8))
        surface.blit(lbl_fast, lbl_fast.get_rect(topright=(track.right, track.bottom + 8)))

        # Manual Typed Speed Input
        lbl_type = self._font_body.render("Or type custom speed (0.5 - 10000):", True, theme.muted_text_color)
        surface.blit(lbl_type, (layout.card_rect.x + 28, layout.speed_input_rect.y + 7))

        inp = layout.speed_input_rect
        inp_bg = (14, 30, 14) if ui_state.speed_input_focused else (20, 40, 18)
        if ui_state.speed_input_error:
            inp_border = (232, 96, 88)
        elif ui_state.speed_input_focused:
            inp_border = _ACCENT_GOLD
        else:
            inp_border = theme.button_border_color
        pygame.draw.rect(surface, inp_bg, inp, border_radius=7)
        pygame.draw.rect(surface, inp_border, inp, width=2, border_radius=7)
        cursor = "|" if (ui_state.speed_input_focused and (pygame.time.get_ticks() // 450) % 2 == 0) else ""
        inp_txt = self._font_body_bold.render(f"{ui_state.speed_input_text}{cursor}", True, theme.text_color)
        surface.blit(inp_txt, inp_txt.get_rect(midleft=(inp.x + 10, inp.centery)))

        apply_hover = ui_state.hover_id == "speed_apply"
        apply_bg = theme.button_hover_color if apply_hover else theme.button_color
        pygame.draw.rect(surface, apply_bg, layout.speed_apply_rect, border_radius=7)
        pygame.draw.rect(surface, theme.button_border_color, layout.speed_apply_rect, width=2, border_radius=7)
        apply_txt = self._font_body_bold.render("Apply", True, theme.text_color)
        surface.blit(apply_txt, apply_txt.get_rect(center=layout.speed_apply_rect.center))

        # Section 2: Mode / AI Selector (picking mid-play restarts game)
        sec_mode = self._font_section.render(
            "Control Mode / AI Version (selecting restarts run):",
            True,
            theme.text_color,
        )
        surface.blit(sec_mode, (layout.card_rect.x + 28, layout.card_rect.y + 216))

        for mode in CONTROL_MODES:
            rect = layout.mode_item_rects[mode.id]
            selected = ui_state.active_mode_id == mode.id
            hovered = ui_state.hover_id == f"mode:{mode.id}"

            if selected:
                bg = (68, 140, 62)
                border = _ACCENT_GOLD
                fg = _ACCENT_GOLD
            elif hovered:
                bg = (48, 100, 44)
                border = theme.button_border_color
                fg = theme.text_color
            else:
                bg = (28, 60, 26)
                border = (62, 104, 58)
                fg = theme.text_color

            pygame.draw.rect(surface, bg, rect, border_radius=8)
            pygame.draw.rect(surface, border, rect, width=2 if selected else 1, border_radius=8)
            txt = self._font_small.render(mode.label, True, fg)
            surface.blit(txt, txt.get_rect(center=rect.center))

        # Bottom action buttons: Resume & Restart
        res_hover = ui_state.hover_id == "pause_resume"
        pygame.draw.rect(
            surface,
            (84, 158, 72) if res_hover else (64, 128, 56),
            layout.resume_button_rect,
            border_radius=9,
        )
        pygame.draw.rect(surface, _ACCENT_GOLD, layout.resume_button_rect, width=2, border_radius=9)
        res_txt = self._font_body_bold.render("Resume Game (P)", True, theme.text_color)
        surface.blit(res_txt, res_txt.get_rect(center=layout.resume_button_rect.center))

        rst_hover = ui_state.hover_id == "pause_restart"
        pygame.draw.rect(
            surface,
            theme.button_hover_color if rst_hover else theme.button_color,
            layout.restart_button_rect,
            border_radius=9,
        )
        pygame.draw.rect(surface, theme.button_border_color, layout.restart_button_rect, width=2, border_radius=9)
        rst_txt = self._font_body_bold.render("Restart Run (R)", True, theme.text_color)
        surface.blit(rst_txt, rst_txt.get_rect(center=layout.restart_button_rect.center))
