"""Pygame input adapter mapping keyboard/mouse events to game actions and UI interactions."""

from __future__ import annotations

from dataclasses import dataclass
import pygame

from snake_game.ai.modes import CONTROL_MODES
from snake_game.domain.types import GameAction, GamePhase
from snake_game.pygame_client.hud import HudRenderer
from snake_game.pygame_client.ui_state import (
    MAX_MANUAL_TPS,
    MIN_MANUAL_TPS,
    ClientUiState,
    GameOverLayout,
    PauseMenuLayout,
    format_tps,
    slider_ratio_to_tps,
)

_KEY_TO_ACTION: dict[int, GameAction] = {
    pygame.K_w: GameAction.MOVE_UP,
    pygame.K_s: GameAction.MOVE_DOWN,
    pygame.K_a: GameAction.MOVE_LEFT,
    pygame.K_d: GameAction.MOVE_RIGHT,
}


@dataclass(slots=True)
class InputPollResult:
    """Combined output of polling Pygame events for one frame."""

    actions: list[GameAction]
    toggle_pause: bool = False
    new_tps: float | None = None
    selected_mode_id: str | None = None


class PygameInputAdapter:
    """Translates raw Pygame events into GameActions plus Pause/Speed/Mode UI events."""

    def __init__(
        self,
        hud: HudRenderer,
        pause_layout: PauseMenuLayout | None = None,
        game_over_layout: GameOverLayout | None = None,
    ) -> None:
        self._hud = hud
        self._pause_layout = pause_layout
        self._game_over_layout = game_over_layout
        self.restart_hovered: bool = False

    def poll(
        self,
        events: list[pygame.event.Event],
        *,
        ui_state: ClientUiState | None = None,
        phase: GamePhase = GamePhase.READY,
        is_ai_active: bool = False,
    ) -> InputPollResult:
        """Process Pygame events and update hover/focus state."""
        result = InputPollResult(actions=[])

        for event in events:
            if event.type == pygame.QUIT:
                result.actions.append(GameAction.QUIT)
                continue

            if event.type == pygame.MOUSEMOTION:
                self._handle_mouse_motion(event.pos, ui_state, phase, result)
                continue

            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if ui_state is not None:
                    ui_state.slider_dragging = False
                continue

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self._handle_mouse_down(event.pos, ui_state, phase, result)
                continue

            if event.type == pygame.KEYDOWN:
                self._handle_key_down(event, ui_state, phase, is_ai_active, result)

        return result

    def _slider_tps_at_x(self, mx: int) -> float | None:
        if self._pause_layout is None:
            return None
        track = self._pause_layout.slider_track_rect
        if track.width <= 0:
            return None
        ratio = (mx - track.x) / track.width
        return slider_ratio_to_tps(ratio)

    def _commit_manual_speed(self, ui_state: ClientUiState, result: InputPollResult) -> None:
        raw = ui_state.speed_input_text.strip()
        try:
            val = float(raw)
        except ValueError:
            ui_state.speed_input_error = True
            return

        if not (MIN_MANUAL_TPS <= val <= MAX_MANUAL_TPS):
            ui_state.speed_input_error = True
            return

        ui_state.speed_input_error = False
        ui_state.speed_input_focused = False
        ui_state.speed_input_text = format_tps(val)
        result.new_tps = val

    def _handle_mouse_motion(
        self,
        pos: tuple[int, int],
        ui_state: ClientUiState | None,
        phase: GamePhase,
        result: InputPollResult,
    ) -> None:
        self.restart_hovered = self._hud.restart_button_rect.collidepoint(pos)
        if ui_state is None:
            return

        if ui_state.slider_dragging and ui_state.paused:
            tps = self._slider_tps_at_x(pos[0])
            if tps is not None:
                result.new_tps = tps
                ui_state.speed_input_text = format_tps(tps)
                ui_state.speed_input_error = False

        ui_state.hover_id = self._hit_test_hover(pos, ui_state, phase)

    def _hit_test_hover(
        self,
        pos: tuple[int, int],
        ui_state: ClientUiState,
        phase: GamePhase,
    ) -> str | None:
        if ui_state.mode_dropdown_open:
            for mode in CONTROL_MODES:
                if self._hud.mode_dropdown_item_rects[mode.id].collidepoint(pos):
                    return f"drop:{mode.id}"

        if self._hud.restart_button_rect.collidepoint(pos):
            return "restart"
        if self._hud.pause_button_rect.collidepoint(pos):
            return "pause"
        if self._hud.mode_button_rect.collidepoint(pos):
            return "mode_btn"

        if ui_state.paused and self._pause_layout is not None:
            pl = self._pause_layout
            if pl.resume_button_rect.collidepoint(pos):
                return "pause_resume"
            if pl.restart_button_rect.collidepoint(pos):
                return "pause_restart"
            if pl.speed_apply_rect.collidepoint(pos):
                return "speed_apply"
            if pl.slider_hit_rect.collidepoint(pos):
                return "speed_slider"
            for mode in CONTROL_MODES:
                if pl.mode_item_rects[mode.id].collidepoint(pos):
                    return f"mode:{mode.id}"

        if phase in (GamePhase.GAME_OVER, GamePhase.WON) and self._game_over_layout is not None:
            if self._game_over_layout.restart_button_rect.collidepoint(pos):
                return "gameover_restart"

        return None

    def _handle_mouse_down(
        self,
        pos: tuple[int, int],
        ui_state: ClientUiState | None,
        phase: GamePhase,
        result: InputPollResult,
    ) -> None:
        # 1. Dropdown overlay takes precedence when open.
        if ui_state is not None and ui_state.mode_dropdown_open:
            for mode in CONTROL_MODES:
                if self._hud.mode_dropdown_item_rects[mode.id].collidepoint(pos):
                    result.selected_mode_id = mode.id
                    ui_state.mode_dropdown_open = False
                    ui_state.paused = False
                    ui_state.speed_input_focused = False
                    return
            if self._hud.mode_button_rect.collidepoint(pos):
                ui_state.mode_dropdown_open = False
                return
            ui_state.mode_dropdown_open = False

        # 2. HUD Bar buttons always stay interactive.
        if self._hud.restart_button_rect.collidepoint(pos):
            if ui_state is not None:
                ui_state.paused = False
                ui_state.speed_input_focused = False
                ui_state.mode_dropdown_open = False
            result.actions.append(GameAction.RESTART)
            return

        if ui_state is not None and self._hud.pause_button_rect.collidepoint(pos):
            ui_state.mode_dropdown_open = False
            ui_state.speed_input_focused = False
            result.toggle_pause = True
            return

        if ui_state is not None and self._hud.mode_button_rect.collidepoint(pos):
            ui_state.mode_dropdown_open = not ui_state.mode_dropdown_open
            ui_state.speed_input_focused = False
            return

        # 3. Pause Menu modal interactions.
        if ui_state is not None and ui_state.paused and self._pause_layout is not None:
            pl = self._pause_layout
            if pl.slider_hit_rect.collidepoint(pos):
                ui_state.slider_dragging = True
                ui_state.speed_input_focused = False
                tps = self._slider_tps_at_x(pos[0])
                if tps is not None:
                    result.new_tps = tps
                    ui_state.speed_input_text = format_tps(tps)
                    ui_state.speed_input_error = False
                return

            if pl.speed_input_rect.collidepoint(pos):
                ui_state.speed_input_focused = True
                ui_state.speed_input_error = False
                return

            if pl.speed_apply_rect.collidepoint(pos):
                self._commit_manual_speed(ui_state, result)
                return

            for mode in CONTROL_MODES:
                if pl.mode_item_rects[mode.id].collidepoint(pos):
                    ui_state.speed_input_focused = False
                    result.selected_mode_id = mode.id
                    return

            if pl.resume_button_rect.collidepoint(pos):
                if ui_state.speed_input_focused:
                    self._commit_manual_speed(ui_state, result)
                ui_state.speed_input_focused = False
                result.toggle_pause = True
                return

            if pl.restart_button_rect.collidepoint(pos):
                ui_state.speed_input_focused = False
                ui_state.paused = False
                result.actions.append(GameAction.RESTART)
                return

            ui_state.speed_input_focused = False
            return

        # 4. Game Over / Victory card Restart button.
        if (
            phase in (GamePhase.GAME_OVER, GamePhase.WON)
            and self._game_over_layout is not None
            and self._game_over_layout.restart_button_rect.collidepoint(pos)
        ):
            result.actions.append(GameAction.RESTART)

    def _handle_key_down(
        self,
        event: pygame.event.Event,
        ui_state: ClientUiState | None,
        phase: GamePhase,
        is_ai_active: bool,
        result: InputPollResult,
    ) -> None:
        key = event.key

        # Manual numeric speed typing captures keyboard input while focused.
        if ui_state is not None and ui_state.paused and ui_state.speed_input_focused:
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self._commit_manual_speed(ui_state, result)
            elif key == pygame.K_ESCAPE:
                ui_state.speed_input_focused = False
                ui_state.speed_input_error = False
                ui_state.speed_input_text = format_tps(ui_state.ticks_per_second)
            elif key == pygame.K_BACKSPACE:
                ui_state.speed_input_text = ui_state.speed_input_text[:-1]
                ui_state.speed_input_error = False
            elif getattr(event, "unicode", ""):
                ch = event.unicode
                if (ch.isdigit() or (ch == "." and "." not in ui_state.speed_input_text)) and len(
                    ui_state.speed_input_text
                ) < 8:
                    ui_state.speed_input_text += ch
                    ui_state.speed_input_error = False
            return

        if key == pygame.K_p and ui_state is not None:
            ui_state.mode_dropdown_open = False
            result.toggle_pause = True
            return

        if key == pygame.K_ESCAPE:
            if ui_state is not None and ui_state.mode_dropdown_open:
                ui_state.mode_dropdown_open = False
                return
            if ui_state is not None and ui_state.paused:
                result.toggle_pause = True
                return
            result.actions.append(GameAction.QUIT)
            return

        if key == pygame.K_r:
            if ui_state is not None:
                ui_state.paused = False
                ui_state.mode_dropdown_open = False
                ui_state.speed_input_focused = False
            result.actions.append(GameAction.RESTART)
            return

        if (
            key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)
            and phase in (GamePhase.GAME_OVER, GamePhase.WON)
            and (ui_state is None or not ui_state.paused)
        ):
            if ui_state is not None:
                ui_state.mode_dropdown_open = False
            result.actions.append(GameAction.RESTART)
            return

        if ui_state is not None and (ui_state.paused or ui_state.mode_dropdown_open):
            return

        if not is_ai_active:
            action = _KEY_TO_ACTION.get(key)
            if action is not None:
                result.actions.append(action)
