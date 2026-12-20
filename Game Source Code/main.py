"""Composition root assembling plugins into the Snake application."""

from __future__ import annotations

from pathlib import Path

from snake_engine import App
from snake_game.adapters import HighScorePersistencePlugin, JsonHighScoreStore
from snake_game.config import GameConfig
from snake_game.domain import SnakeSimulationPlugin
from snake_game.pygame_client import PygameClientPlugin


def create_app(config: GameConfig | None = None) -> tuple[App, PygameClientPlugin]:
    """Wire together the decoupled simulation, persistence, and pygame-ce client plugins."""
    cfg = config or GameConfig(
        assets_dir=Path(__file__).resolve().parent / "Graphics",
        highscore_path=Path(__file__).resolve().parent / "highscore.json",
    )
    app = App()
    client = PygameClientPlugin(cfg)
    app.add_plugin(SnakeSimulationPlugin(cfg))
    app.add_plugin(HighScorePersistencePlugin(JsonHighScoreStore(cfg.highscore_path)))
    app.add_plugin(client)
    return app, client


def main() -> None:
    app, client = create_app()
    client.run(app)


if __name__ == "__main__":
    main()
