"""PygameClientPlugin: owns the pygame-ce window, clock, fixed-timestep loop, and rendering."""

from __future__ import annotations

import ctypes
import os
import sys

import pygame

from snake_engine import App, CommandQueue, FixedTimestep, Phase
from snake_game.config import GameConfig
from snake_game.domain.components import FoodItem, GameSessionState, SnakeBody
from snake_game.domain.types import GameAction, GamePhase
from snake_game.pygame_client.assets import SpriteAssets
from snake_game.pygame_client.background import build_background_surface
from snake_game.pygame_client.hud import HudRenderer
from snake_game.pygame_client.input_adapter import PygameInputAdapter
from snake_game.pygame_client.renderer import PygameRenderer


class PygameClientPlugin:
    """Presentation and input plugin decoupling pygame-ce from the Snake simulation."""

    def __init__(self, config: GameConfig) -> None:
        self._config = config
        self._screen: pygame.Surface | None = None
        self._clock: pygame.time.Clock | None = None
        self._timestep = FixedTimestep(
            step_seconds=1.0 / config.timing.ticks_per_second,
            max_frame_seconds=config.timing.max_frame_seconds,
        )
        self._input_adapter: PygameInputAdapter | None = None
        self._renderer: PygameRenderer | None = None

    def build(self, app: App) -> None:
        app.add_system(Phase.STARTUP, self._startup_system, priority=-10)
        app.add_system(Phase.INPUT, self._input_system, priority=0)
        app.add_system(Phase.RENDER, self._render_system, priority=0)
        app.add_system(Phase.SHUTDOWN, self._shutdown_system, priority=10)

    def _startup_system(self, app: App) -> None:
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
        hud = HudRenderer(self._config, assets)
        self._input_adapter = PygameInputAdapter(hud)
        self._renderer = PygameRenderer(self._config, background, assets, hud)

    def _input_system(self, app: App) -> None:
        if self._input_adapter is None:
            return
        commands: CommandQueue[GameAction] = app.resources.require(CommandQueue)
        self._input_adapter.process_events(commands)

    def _render_system(self, app: App) -> None:
        if self._screen is None or self._renderer is None:
            return
        session = app.resources.require(GameSessionState)
        snake_entries = list(app.world.query_one(SnakeBody))
        snake = snake_entries[0][1] if snake_entries else None
        foods = [food for _, food in app.world.query_one(FoodItem)]
        self._renderer.render(self._screen, session, snake, foods)
        pygame.display.flip()

    def _shutdown_system(self, app: App) -> None:
        pygame.quit()

    def run(self, app: App) -> None:
        """Execute the decoupled fixed-timestep update + variable-FPS render loop."""
        app.startup()
        assert self._clock is not None
        session = app.resources.require(GameSessionState)

        try:
            while app.running:
                frame_seconds = self._clock.tick(self._config.timing.render_fps) / 1000.0

                app.run_phase(Phase.INPUT)
                if not app.running:
                    break

                prev_phase = session.phase
                app.run_phase(Phase.PRE_UPDATE)
                if not app.running:
                    break

                # Avoid consuming idle READY time as backlog on the first move tick.
                if prev_phase is not GamePhase.PLAYING or session.phase is not GamePhase.PLAYING:
                    self._timestep.reset()
                else:
                    due_steps = self._timestep.advance(frame_seconds)
                    for _ in range(due_steps):
                        app.run_phase(Phase.FIXED_UPDATE)
                        if session.phase is not GamePhase.PLAYING:
                            self._timestep.reset()
                            break

                app.run_phase(Phase.POST_UPDATE)
                app.run_phase(Phase.RENDER)
        finally:
            app.shutdown()
