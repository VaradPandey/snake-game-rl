"""External adapters (persistence, RL environment, future audio/telemetry)."""

from snake_game.adapters.rl_env import HeadlessSnakeEnv
from snake_game.adapters.storage import (
    HighScorePersistencePlugin,
    HighScoreStore,
    InMemoryHighScoreStore,
    JsonHighScoreStore,
)

__all__ = [
    "HeadlessSnakeEnv",
    "HighScorePersistencePlugin",
    "HighScoreStore",
    "InMemoryHighScoreStore",
    "JsonHighScoreStore",
]
