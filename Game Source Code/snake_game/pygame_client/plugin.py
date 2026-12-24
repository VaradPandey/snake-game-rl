"""Pygame-CE client plugin hosting the window, fixed-step loop, UI overlays, and AI modes."""

from __future__ import annotations

import ctypes
import os
import sys
import time
import pygame

from snake_engine import App, CommandQueue, FixedTimestep, Phase
from snake_game.ai.controller import SnakeAiController
from snake_game.config import GameConfig
from snake_game.domain.components import FoodItem, GameSessionState, GridBounds, SnakeBody, TurnBuffer
from snake_game.domain.events import GameRestartedEvent
from snake_game.domain.types import GameAction, GamePhase
from snake_game.pygame_client.assets import SpriteAssets
from snake_game.pygame_client.background import build_background_surface
from snake_game.pygame_client.hud import HudRenderer
from snake_game.pygame_client.input_adapter import PygameInputAdapter
from snake_game.pygame_client.renderer import PygameRenderer
from snake_game.pygame_client.ui_state import (
    MAX_MANUAL_TPS,
    MIN_MANUAL_TPS,
    ClientUiState,
    format_tps,
)

_FRAME_STEP_BUDGET_SECONDS = 0.025


class PygameClientPlugin:
    """Owns Pygame window creation, rendering, Pause/Speed/Mode UI, and optional AI playback."""

    def __init__(
        self,
        config: GameConfig,
        *,
        ai_controller: SnakeAiController | None = None,
        initial_mode_id: str = "human",
    ) -> None:
        self._config = config
        self._screen: pygame.Surface | None = None
        self._clock: pygame.time.Clock | None = None
        self._renderer: PygameRenderer | None = None
        self._hud: HudRenderer | None = None
        self._input_adapter: PygameInputAdapter | None = None
        self._timestep = FixedTimestep(
            step_seconds=1.0 / max(MIN_MANUAL_TPS, config.timing.ticks_per_second),
            max_frame_seconds=config.timing.max_frame_seconds,
        )
        self._ai_controller = ai_controller or SnakeAiController(
            config.ai_models_path,
            initial_mode_id=initial_mode_id,
            seed=config.seed,
        )
        self.ui_state = ClientUiState(
            active_mode_id=self._ai_controller.mode.id,
            ticks_per_second=config.timing.ticks_per_second,
            speed_input_text=format_tps(config.timing.ticks_per_second),
        )

    def build(self, app: App) -> None:
        if not app.resources.contains(CommandQueue):
            app.resources.insert(CommandQueue[GameAction]())
        app.resources.insert(self.ui_state)
        app.events.subscribe(GameRestartedEvent, self._on_game_restarted)
        app.add_system(Phase.STARTUP, self._startup_system, priority=10)
        app.add_system(Phase.INPUT, self._input_system, priority=0)
        app.add_system(Phase.RENDER, self._render_system, priority=0)
        app.add_system(Phase.SHUTDOWN, self._shutdown_system, priority=0)

    def _on_game_restarted(self, _event: GameRestartedEvent) -> None:
        self._ai_controller.reset_episode()
        self._timestep.reset()
        self.ui_state.ai_triggers_fired = 0

    def apply_speed(self, tps: float) -> float:
        """Clamp and apply ticks-per-second to both UI state and FixedTimestep."""
        clamped = max(MIN_MANUAL_TPS, min(MAX_MANUAL_TPS, float(tps)))
        self.ui_state.ticks_per_second = clamped
        self.ui_state.speed_input_text = format_tps(clamped)
        self.ui_state.speed_input_error = False
        self._timestep.step_seconds = 1.0 / clamped
        return clamped

    def toggle_pause(self) -> bool:
        """Toggle pause state and clear accumulated simulation lag."""
        self.ui_state.paused = not self.ui_state.paused
        self.ui_state.slider_dragging = False
        self._timestep.reset()
        return self.ui_state.paused

    def select_mode(self, app: App, mode_id: str) -> None:
        """Switch between Human / AI versions and immediately restart the current run."""
        spec = self._ai_controller.set_mode(mode_id)
        self.ui_state.active_mode_id = spec.id
        self.ui_state.paused = False
        self.ui_state.mode_dropdown_open = False
        self.ui_state.speed_input_focused = False
        self.ui_state.slider_dragging = False
        self._timestep.reset()

        commands: CommandQueue[GameAction] = app.resources.require(CommandQueue)
        commands.push(GameAction.RESTART)

    def _startup_system(self, _app: App) -> None:
        if sys.platform == "win32" and os.environ.get("SDL_VIDEODRIVER") != "dummy":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except (AttributeError, OSError):
                pass

        pygame.init()
        self._screen = pygame.display.set_mode(
            (self._config.window_width, self._config.window_height)
        )
        pygame.display.set_caption(self._config.title)
        self._clock = pygame.time.Clock()

        assets = SpriteAssets(
            self._config.assets_dir,
            self._config.theme.tile_size,
            hud_icon_size=28,
        )
        pygame.display.set_icon(assets.apple)

        background = build_background_surface(self._config)
        self._hud = HudRenderer(self._config, assets)
        self._renderer = PygameRenderer(self._config, background, assets, self._hud)
        self._input_adapter = PygameInputAdapter(
            self._hud,
            pause_layout=self._renderer.pause_layout,
            game_over_layout=self._renderer.game_over_layout,
        )

    def _input_system(self, app: App) -> None:
        assert self._input_adapter is not None
        commands: CommandQueue[GameAction] = app.resources.require(CommandQueue)
        session = app.resources.require(GameSessionState)

        poll_res = self._input_adapter.poll(
            pygame.event.get(),
            ui_state=self.ui_state,
            phase=session.phase,
            is_ai_active=self._ai_controller.is_ai_active,
        )

        if poll_res.new_tps is not None:
            self.apply_speed(poll_res.new_tps)

        if poll_res.toggle_pause:
            self.toggle_pause()

        if poll_res.selected_mode_id is not None:
            self.select_mode(app, poll_res.selected_mode_id)

        for action in poll_res.actions:
            commands.push(action)

    def _render_system(self, app: App) -> None:
        assert self._screen is not None
        assert self._renderer is not None
        assert self._input_adapter is not None

        session = app.resources.require(GameSessionState)
        _, snake = next(app.world.query_one(SnakeBody))
        foods = [food for _, food in app.world.query_one(FoodItem)]

        self._renderer.render(
            self._screen,
            session,
            snake,
            foods,
            restart_hovered=self._input_adapter.restart_hovered,
            ui_state=self.ui_state,
        )
        pygame.display.flip()

    def _shutdown_system(self, _app: App) -> None:
        if pygame.get_init():
            pygame.quit()

    def _step_ai_tick(self, app: App, session: GameSessionState) -> None:
        """Compute one AI decision and advance the simulation by exactly one tick."""
        bounds = app.resources.require(GridBounds)
        _, snake = next(app.world.query_one(SnakeBody))
        food_entries = list(app.world.query_one(FoodItem))
        food = food_entries[0][1] if food_entries else None

        ai_action = self._ai_controller.decide_action(bounds, snake, food)
        if ai_action is None:
            return

        commands: CommandQueue[GameAction] = app.resources.require(CommandQueue)
        was_ready = session.phase is GamePhase.READY
        commands.push(ai_action)
        app.run_phase(Phase.PRE_UPDATE)
        # SnakeSimulationPlugin immediately advances 1 tick when transitioning READY -> PLAYING.
        if not was_ready:
            app.run_phase(Phase.FIXED_UPDATE)
        self._ai_controller.observe_post_step(session)
        self.ui_state.ai_triggers_fired = self._ai_controller.loop_triggers_fired

    def step_live_frame(self, app: App, frame_dt: float) -> None:
        """Execute one live client frame with immediate human turn snap and bounded AI steps."""
        session = app.resources.require(GameSessionState)
        prev_phase = session.phase
        turn_buffers = list(app.world.query_one(TurnBuffer))
        had_queued = bool(turn_buffers and len(turn_buffers[0][1].pending) > 0)

        app.run_phase(Phase.INPUT)
        if not app.running:
            return

        app.run_phase(Phase.PRE_UPDATE)
        if not app.running:
            return

        snapped_this_frame = False
        if (
            prev_phase is GamePhase.READY
            and session.phase is GamePhase.PLAYING
            and not self._ai_controller.is_ai_active
        ):
            # Starting from READY already advanced 1 initial tick inside PRE_UPDATE.
            self._timestep.reset()
            snapped_this_frame = True
        elif (
            prev_phase is GamePhase.PLAYING
            and session.phase is GamePhase.PLAYING
            and not self._ai_controller.is_ai_active
            and not self.ui_state.paused
            and not had_queued
        ):
            turn_buffers_after = list(app.world.query_one(TurnBuffer))
            if turn_buffers_after and len(turn_buffers_after[0][1].pending) > 0:
                app.run_phase(Phase.FIXED_UPDATE)
                self._timestep.reset()
                snapped_this_frame = True

        if (
            self.ui_state.paused
            or session.phase in (GamePhase.READY, GamePhase.GAME_OVER, GamePhase.WON)
        ):
            self._timestep.reset()
        elif not snapped_this_frame:
            due_steps = self._timestep.advance(frame_dt)
            loop_t0 = time.perf_counter()
            for step_idx in range(due_steps):
                if session.phase in (GamePhase.GAME_OVER, GamePhase.WON):
                    self._timestep.reset()
                    break

                if self._ai_controller.is_ai_active:
                    self._step_ai_tick(app, session)
                else:
                    app.run_phase(Phase.FIXED_UPDATE)

                if step_idx + 1 < due_steps and (
                    time.perf_counter() - loop_t0
                ) >= _FRAME_STEP_BUDGET_SECONDS:
                    self._timestep.reset()
                    break

        app.run_phase(Phase.POST_UPDATE)
        app.run_phase(Phase.RENDER)

    def run(self, app: App) -> None:
        """Run the high-refresh fixed-timestep game loop until QUIT."""
        app.startup()
        try:
            assert self._clock is not None
            self._timestep.reset()
            prev_t = time.perf_counter()

            while app.running:
                self._clock.tick(self._config.timing.render_fps)
                now = time.perf_counter()
                frame_dt = now - prev_t
                prev_t = now
                self.step_live_frame(app, frame_dt)
        finally:
            app.shutdown()
