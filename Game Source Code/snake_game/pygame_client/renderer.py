"""Pygame-ce rendering system translating ECS world state into sprites and overlays."""

from __future__ import annotations

import pygame

from snake_game.config import GameConfig
from snake_game.domain.components import FoodItem, GameSessionState, SnakeBody
from snake_game.domain.types import DeathReason, Direction, GamePhase, GridPos
from snake_game.pygame_client.assets import SpriteAssets
from snake_game.pygame_client.hud import HudRenderer

_DIR_TO_HEAD_KEY: dict[tuple[int, int], str] = {
    (0, -1): "head_up",
    (0, 1): "head_down",
    (-1, 0): "head_left",
    (1, 0): "head_right",
}

_REL_TO_TAIL_KEY: dict[tuple[int, int], str] = {
    (0, -1): "tail_up",
    (0, 1): "tail_down",
    (-1, 0): "tail_left",
    (1, 0): "tail_right",
}

_CORNER_PAIR_TO_KEY: dict[frozenset[tuple[int, int]], str] = {
    frozenset({(0, -1), (-1, 0)}): "body_topleft",
    frozenset({(0, -1), (1, 0)}): "body_topright",
    frozenset({(0, 1), (-1, 0)}): "body_bottomleft",
    frozenset({(0, 1), (1, 0)}): "body_bottomright",
}


def select_segment_sprite_key(
    index: int,
    segments: list[GridPos],
    fallback_direction: Direction,
) -> str:
    """Resolve the sprite key for snake segment index from head (0) to tail (n-1)."""
    count = len(segments)
    if index == 0:
        vec = segments[0] - segments[1] if count > 1 else fallback_direction.vector
        return _DIR_TO_HEAD_KEY.get(vec, "head_right")

    if index == count - 1:
        vec = segments[index] - segments[index - 1]
        return _REL_TO_TAIL_KEY.get(vec, "tail_left")

    prev_rel = segments[index - 1] - segments[index]
    next_rel = segments[index + 1] - segments[index]
    if prev_rel[0] == next_rel[0]:
        return "body_vertical"
    if prev_rel[1] == next_rel[1]:
        return "body_horizontal"
    return _CORNER_PAIR_TO_KEY.get(frozenset({prev_rel, next_rel}), "body_horizontal")


class PygameRenderer:
    """Draws the cached green board, HUD, apple, snake sprites, and game-state overlays."""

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
        self._title_font = pygame.font.SysFont("segoeui,arial,sans-serif", 34, bold=True)
        self._body_font = pygame.font.SysFont("segoeui,arial,sans-serif", 20, bold=False)
        self._hint_font = pygame.font.SysFont("segoeui,arial,sans-serif", 18, bold=True)

        self._board_x = config.theme.border_thickness
        self._board_y = config.theme.hud_height + config.theme.border_thickness
        self._tile = config.theme.tile_size

    def render(
        self,
        screen: pygame.Surface,
        session: GameSessionState,
        snake: SnakeBody | None,
        foods: list[FoodItem],
    ) -> None:
        screen.blit(self._background, (0, 0))
        self._hud.draw(screen, session)

        for food in foods:
            px = self._cell_to_px(food.position)
            screen.blit(self._assets.apple, px)

        if snake is not None and snake.segments:
            segments = list(snake.segments)
            for idx, seg in enumerate(segments):
                sprite_key = select_segment_sprite_key(idx, segments, snake.direction)
                screen.blit(self._assets.sprites[sprite_key], self._cell_to_px(seg))

        if session.phase is GamePhase.READY:
            self._draw_ready_banner(screen)
        elif session.phase in (GamePhase.GAME_OVER, GamePhase.WON):
            self._draw_end_overlay(screen, session)

    def _cell_to_px(self, pos: GridPos) -> tuple[int, int]:
        return (self._board_x + pos.x * self._tile, self._board_y + pos.y * self._tile)

    def _draw_ready_banner(self, screen: pygame.Surface) -> None:
        theme = self._config.theme
        text = self._hint_font.render("Press W A S D to Start", True, theme.text_color)
        banner_w = text.get_width() + 36
        banner_h = text.get_height() + 18
        banner_x = self._board_x + (self._config.board_pixel_width - banner_w) // 2
        banner_y = self._board_y + self._config.board_pixel_height - banner_h - 24

        pill = pygame.Surface((banner_w, banner_h), pygame.SRCALPHA)
        pygame.draw.rect(pill, (42, 72, 24, 205), pill.get_rect(), border_radius=12)
        pygame.draw.rect(
            pill, theme.button_border_color, pill.get_rect(), width=2, border_radius=12
        )
        pill.blit(text, text.get_rect(center=(banner_w // 2, banner_h // 2)))
        screen.blit(pill, (banner_x, banner_y))

    def _draw_end_overlay(self, screen: pygame.Surface, session: GameSessionState) -> None:
        theme = self._config.theme
        board_rect = pygame.Rect(
            self._board_x,
            self._board_y,
            self._config.board_pixel_width,
            self._config.board_pixel_height,
        )
        dim = pygame.Surface(board_rect.size, pygame.SRCALPHA)
        dim.fill(theme.overlay_bg_color)
        screen.blit(dim, board_rect.topleft)

        card_w, card_h = 340, 185
        card_rect = pygame.Rect(0, 0, card_w, card_h)
        card_rect.center = board_rect.center
        pygame.draw.rect(screen, theme.overlay_card_color, card_rect, border_radius=14)
        pygame.draw.rect(
            screen, theme.button_border_color, card_rect, width=2, border_radius=14
        )

        heading_text = "YOU WIN!" if session.phase is GamePhase.WON else "GAME OVER"
        if session.death_reason is DeathReason.WALL_COLLISION:
            reason_text = "You hit the border wall."
        elif session.death_reason is DeathReason.SELF_COLLISION:
            reason_text = "You bit your own tail."
        else:
            reason_text = (
                f"You filled the entire {self._config.grid.width}x{self._config.grid.height} grid!"
            )

        score_text = f"Score: {session.score}   |   High Score: {session.high_score}"
        hint_text = "Click Restart or press R to play again"

        cx = card_rect.centerx
        cy = card_rect.top
        heading = self._title_font.render(heading_text, True, theme.text_color)
        reason = self._body_font.render(reason_text, True, theme.muted_text_color)
        scores = self._hint_font.render(score_text, True, theme.text_color)
        hint = self._body_font.render(hint_text, True, theme.muted_text_color)

        screen.blit(heading, heading.get_rect(center=(cx, cy + 40)))
        screen.blit(reason, reason.get_rect(center=(cx, cy + 78)))
        screen.blit(scores, scores.get_rect(center=(cx, cy + 114)))
        screen.blit(hint, hint.get_rect(center=(cx, cy + 150)))
