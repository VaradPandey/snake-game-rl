"""Translates pygame-ce keyboard and mouse events into logical engine Actions."""

from __future__ import annotations

import pygame

from snake_engine import ActionMap, CommandQueue
from snake_game.domain.types import GameAction
from snake_game.pygame_client.hud import HudRenderer


def create_default_action_map() -> ActionMap[GameAction]:
    """Bind WASD movement plus R for restart and Escape for quit."""
    return ActionMap(
        {
            pygame.K_w: GameAction.MOVE_UP,
            pygame.K_s: GameAction.MOVE_DOWN,
            pygame.K_a: GameAction.MOVE_LEFT,
            pygame.K_d: GameAction.MOVE_RIGHT,
            pygame.K_r: GameAction.RESTART,
            pygame.K_ESCAPE: GameAction.QUIT,
        }
    )


class PygameInputAdapter:
    """Polls pygame events and pushes logical GameActions to CommandQueue."""

    def __init__(
        self,
        hud: HudRenderer,
        action_map: ActionMap[GameAction] | None = None,
    ) -> None:
        self._hud = hud
        self._action_map = action_map or create_default_action_map()

    def process_events(self, commands: CommandQueue[GameAction]) -> None:
        mouse_pos = pygame.mouse.get_pos()
        self._hud.restart_hovered = self._hud.restart_button_rect.collidepoint(mouse_pos)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                commands.push(GameAction.QUIT)
            elif event.type == pygame.KEYDOWN:
                action = self._action_map.resolve(event.key)
                if action is not None:
                    commands.push(action)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self._hud.restart_button_rect.collidepoint(event.pos):
                    self._hud.restart_pressed = True
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                was_pressed = self._hud.restart_pressed
                self._hud.restart_pressed = False
                if was_pressed and self._hud.restart_button_rect.collidepoint(event.pos):
                    commands.push(GameAction.RESTART)
