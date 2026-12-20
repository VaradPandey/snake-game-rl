"""Integration tests for persistence, RL adapter, and headless pygame-ce client."""

from __future__ import annotations

import os
from pathlib import Path

import pygame

from snake_engine import App
from snake_game.adapters import (
    HeadlessSnakeEnv,
    HighScorePersistencePlugin,
    JsonHighScoreStore,
)
from snake_game.config import GameConfig, GridConfig
from snake_game.domain import (
    FoodItem,
    GamePhase,
    GameSessionState,
    GridPos,
    HighScoreUpdatedEvent,
    SnakeBody,
    SnakeSimulationPlugin,
)
from snake_game.pygame_client.assets import SpriteAssets
from snake_game.pygame_client.background import build_background_surface
from snake_game.pygame_client.plugin import PygameClientPlugin
from snake_game.pygame_client.renderer import select_segment_sprite_key


def test_json_highscore_store_and_plugin_order_independence(tmp_path: Path) -> None:
    store_path = tmp_path / "scores.json"
    store = JsonHighScoreStore(store_path)
    assert store.load() == 0
    store.save(17)
    assert store.load() == 17

    # Corrupt file falls back cleanly to 0.
    store_path.write_text("{bad json", encoding="utf-8")
    assert store.load() == 0

    store.save(9)
    cfg = GameConfig(highscore_path=store_path, seed=1)
    app = App()
    # Register persistence BEFORE simulation plugin to prove order independence.
    app.add_plugin(HighScorePersistencePlugin(store))
    app.add_plugin(SnakeSimulationPlugin(cfg))
    app.startup()

    session = app.resources.require(GameSessionState)
    assert session.high_score == 9

    app.events.emit(HighScoreUpdatedEvent(high_score=25))
    app.events.flush()
    assert store.load() == 25


def test_headless_rl_env_step_and_wall_termination() -> None:
    env = HeadlessSnakeEnv(GameConfig(grid=GridConfig(32, 32, 3), seed=7))
    obs = env.reset(seed=7)
    assert obs["grid_size"] == (32, 32)
    assert obs["phase"] == "READY"

    # Walk right until hitting the right border wall from x=16 -> 16 steps to x=32.
    terminated = False
    steps = 0
    while not terminated and steps < 25:
        res = env.step(3)  # MOVE_RIGHT
        terminated = res.terminated
        steps += 1
    assert terminated
    assert res.reward == -1.0


def test_segment_sprite_selection_all_orientations() -> None:
    # Snake bending from head(5,4) -> (5,5) -> (6,5) -> tail(7,5)
    segments = [GridPos(5, 4), GridPos(5, 5), GridPos(6, 5), GridPos(7, 5)]
    from snake_game.domain import Direction

    assert select_segment_sprite_key(0, segments, Direction.UP) == "head_up"
    assert select_segment_sprite_key(1, segments, Direction.UP) == "body_topright"
    assert select_segment_sprite_key(2, segments, Direction.UP) == "body_horizontal"
    assert select_segment_sprite_key(3, segments, Direction.UP) == "tail_right"


def test_pygame_client_headless_render_and_restart_button(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")

    assets_dir = Path(__file__).resolve().parent.parent / "Graphics"
    cfg = GameConfig(
        assets_dir=assets_dir,
        highscore_path=tmp_path / "highscore.json",
        seed=123,
    )
    app = App()
    client = PygameClientPlugin(cfg)
    app.add_plugin(SnakeSimulationPlugin(cfg))
    app.add_plugin(HighScorePersistencePlugin(JsonHighScoreStore(cfg.highscore_path)))
    app.add_plugin(client)

    app.startup()
    try:
        assets = SpriteAssets(assets_dir, cfg.theme.tile_size)
        assert assets.apple.get_size() == (cfg.theme.tile_size, cfg.theme.tile_size)

        bg = build_background_surface(cfg)
        assert bg.get_size() == (cfg.window_width, cfg.window_height)

        # Verify border pixel is border_color and alternating tiles differ.
        assert bg.get_at((2, cfg.theme.hud_height + 2))[:3] == cfg.theme.border_color
        bx = cfg.theme.border_thickness
        by = cfg.theme.hud_height + cfg.theme.border_thickness
        assert bg.get_at((bx + 1, by + 1))[:3] == cfg.theme.light_tile_color
        assert bg.get_at((bx + cfg.theme.tile_size + 1, by + 1))[:3] == cfg.theme.dark_tile_color

        # Simulate pressing D to start, then clicking the Restart button.
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_d))
        from snake_engine import Phase

        app.run_phase(Phase.INPUT)
        app.run_phase(Phase.PRE_UPDATE)
        session = app.resources.require(GameSessionState)
        assert session.phase is GamePhase.PLAYING

        assert client._input_adapter is not None
        btn_center = client._input_adapter._hud.restart_button_rect.center
        pygame.event.post(
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=btn_center)
        )
        pygame.event.post(
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=btn_center)
        )
        app.run_phase(Phase.INPUT)
        app.run_phase(Phase.PRE_UPDATE)
        app.run_phase(Phase.RENDER)

        assert session.phase is GamePhase.READY
        assert session.score == 0
    finally:
        app.shutdown()
