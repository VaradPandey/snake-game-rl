"""Composition root wiring the Snake engine, simulation, persistence, AI, and Pygame UI."""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure 'Game Source Code/' stays on sys.path both from source and PyInstaller bundles.
_ENTRY_DIR = Path(__file__).resolve().parent
if str(_ENTRY_DIR) not in sys.path:
    sys.path.insert(0, str(_ENTRY_DIR))

from snake_engine import App
from snake_game.adapters import HighScorePersistencePlugin, JsonHighScoreStore
from snake_game.config import GameConfig
from snake_game.domain import SnakeSimulationPlugin
from snake_game.pygame_client import PygameClientPlugin


def create_app(config: GameConfig | None = None, *, initial_mode_id: str = "human") -> tuple[App, PygameClientPlugin]:
    """Assemble all decoupled game plugins and return the configured App and client."""
    cfg = config or GameConfig()
    store = JsonHighScoreStore(cfg.highscore_path)

    app = App()
    client = PygameClientPlugin(cfg, initial_mode_id=initial_mode_id)
    app.add_plugin(SnakeSimulationPlugin(cfg))
    app.add_plugin(HighScorePersistencePlugin(store))
    app.add_plugin(client)
    return app, client


def main() -> None:
    app, client = create_app()
    client.run(app)


if __name__ == "__main__":
    main()
