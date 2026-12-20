"""Unit tests for the pure 64x64 Snake simulation domain."""

from __future__ import annotations

from collections import deque

from snake_engine import App, CommandQueue, Phase
from snake_game.config import GameConfig, GridConfig
from snake_game.domain import (
    AppleEatenEvent,
    DeathReason,
    Direction,
    FoodItem,
    GameAction,
    GameOverEvent,
    GamePhase,
    GameRestartedEvent,
    GameSessionState,
    GridBounds,
    GridPos,
    HighScoreUpdatedEvent,
    SnakeBody,
    SnakeSimulationPlugin,
    TurnBuffer,
)


def _make_sim(seed: int = 42) -> tuple[App, SnakeSimulationPlugin]:
    cfg = GameConfig(grid=GridConfig(width=64, height=64, initial_length=3), seed=seed)
    app = App()
    sim = SnakeSimulationPlugin(cfg)
    app.add_plugin(sim)
    app.startup()
    return app, sim


def _get_snake(app: App) -> SnakeBody:
    _, snake = next(app.world.query_one(SnakeBody))
    return snake


def _get_food(app: App) -> FoodItem:
    _, food = next(app.world.query_one(FoodItem))
    return food


def test_initial_32x32_state() -> None:
    cfg = GameConfig(seed=42)
    app = App()
    sim = SnakeSimulationPlugin(cfg)
    app.add_plugin(sim)
    app.startup()

    bounds = app.resources.require(GridBounds)
    session = app.resources.require(GameSessionState)
    snake = _get_snake(app)
    food = _get_food(app)

    assert (bounds.width, bounds.height) == (32, 32)
    assert cfg.timing.ticks_per_second == 6.0
    assert cfg.theme.tile_size == 26
    assert session.phase is GamePhase.READY
    assert session.score == 0
    assert snake.length == 3
    assert snake.head == GridPos(16, 16)
    assert snake.direction is Direction.RIGHT
    assert food.position not in snake.segments
    assert 0 <= food.position.x < 32 and 0 <= food.position.y < 32


def test_ready_ignores_reverse_and_starts_on_valid_wasd() -> None:
    app, _ = _make_sim()
    commands: CommandQueue[GameAction] = app.resources.require(CommandQueue)
    session = app.resources.require(GameSessionState)
    snake = _get_snake(app)

    # Pressing A (LEFT) while facing RIGHT in READY should not kill the snake.
    commands.push(GameAction.MOVE_LEFT)
    app.run_phase(Phase.PRE_UPDATE)
    assert session.phase is GamePhase.READY
    assert snake.head == GridPos(32, 32)

    # Pressing W starts playing immediately and moves UP one cell.
    commands.push(GameAction.MOVE_UP)
    app.run_phase(Phase.PRE_UPDATE)
    assert session.phase is GamePhase.PLAYING
    assert snake.direction is Direction.UP
    assert snake.head == GridPos(32, 31)


def test_eating_apple_grows_snake_and_updates_scores() -> None:
    app, _ = _make_sim()
    commands: CommandQueue[GameAction] = app.resources.require(CommandQueue)
    session = app.resources.require(GameSessionState)
    snake = _get_snake(app)
    food = _get_food(app)

    eaten_events: list[AppleEatenEvent] = []
    high_events: list[HighScoreUpdatedEvent] = []
    app.events.subscribe(AppleEatenEvent, eaten_events.append)
    app.events.subscribe(HighScoreUpdatedEvent, high_events.append)

    # Place apple directly ahead of the initial snake.
    food.position = GridPos(33, 32)
    commands.push(GameAction.MOVE_RIGHT)
    app.run_phase(Phase.PRE_UPDATE)

    assert session.score == 1
    assert session.high_score == 1
    assert snake.length == 4
    assert snake.head == GridPos(33, 32)
    assert food.position not in snake.segments
    assert len(eaten_events) == 1
    assert eaten_events[0].new_length == 4
    assert len(high_events) == 1


def test_wall_collision_kills_snake_on_64x64_border() -> None:
    for direction, start_pos in (
        (Direction.RIGHT, GridPos(63, 10)),
        (Direction.LEFT, GridPos(0, 10)),
        (Direction.UP, GridPos(10, 0)),
        (Direction.DOWN, GridPos(10, 63)),
    ):
        app, _ = _make_sim()
        session = app.resources.require(GameSessionState)
        snake = _get_snake(app)
        snake.segments = deque([start_pos, GridPos(30, 30), GridPos(31, 30)])
        snake.direction = direction
        session.phase = GamePhase.PLAYING

        over_events: list[GameOverEvent] = []
        app.events.subscribe(GameOverEvent, over_events.append)

        app.run_phase(Phase.FIXED_UPDATE)
        assert session.phase is GamePhase.GAME_OVER
        assert session.death_reason is DeathReason.WALL_COLLISION
        assert len(over_events) == 1
        assert over_events[0].reason is DeathReason.WALL_COLLISION


def test_self_collision_and_tail_chasing_semantics() -> None:
    # 1. Biting body kills snake.
    app, _ = _make_sim()
    session = app.resources.require(GameSessionState)
    snake = _get_snake(app)
    food = _get_food(app)
    food.position = GridPos(0, 0)
    # Shape: head at (10,10) moving LEFT into body segment (9,10).
    snake.segments = deque(
        [
            GridPos(10, 10),
            GridPos(10, 11),
            GridPos(9, 11),
            GridPos(9, 10),
            GridPos(9, 9),
        ]
    )
    snake.direction = Direction.LEFT
    session.phase = GamePhase.PLAYING
    app.run_phase(Phase.FIXED_UPDATE)
    assert session.phase is GamePhase.GAME_OVER
    assert session.death_reason is DeathReason.SELF_COLLISION

    # 2. Chasing vacated tail tip (not growing) is valid.
    app2, _ = _make_sim()
    session2 = app2.resources.require(GameSessionState)
    snake2 = _get_snake(app2)
    food2 = _get_food(app2)
    food2.position = GridPos(0, 0)
    # 2x2 loop: head at (10,10), tail at (11,10). Moving RIGHT enters vacated (11,10).
    snake2.segments = deque(
        [
            GridPos(10, 10),
            GridPos(10, 11),
            GridPos(11, 11),
            GridPos(11, 10),
        ]
    )
    snake2.direction = Direction.RIGHT
    session2.phase = GamePhase.PLAYING
    app2.run_phase(Phase.FIXED_UPDATE)
    assert session2.phase is GamePhase.PLAYING
    assert snake2.head == GridPos(11, 10)


def test_buffered_wasd_turns_and_restart_preserves_high_score() -> None:
    app, _ = _make_sim()
    commands: CommandQueue[GameAction] = app.resources.require(CommandQueue)
    session = app.resources.require(GameSessionState)
    snake = _get_snake(app)
    food = _get_food(app)

    # Start moving right, eat apple at (33,32), then queue UP and LEFT rapidly.
    food.position = GridPos(33, 32)
    commands.push(GameAction.MOVE_RIGHT)
    app.run_phase(Phase.PRE_UPDATE)
    assert session.score == 1

    # Queue UP then LEFT in a single frame; also attempt forbidden RIGHT reversal.
    commands.push(GameAction.MOVE_UP)
    commands.push(GameAction.MOVE_LEFT)
    commands.push(GameAction.MOVE_RIGHT)  # opposite of LEFT -> ignored by TurnBuffer
    app.run_phase(Phase.PRE_UPDATE)

    _, turn_buf = next(app.world.query_one(TurnBuffer))
    assert list(turn_buf.pending) == [Direction.UP, Direction.LEFT]

    app.run_phase(Phase.FIXED_UPDATE)
    assert snake.direction is Direction.UP
    assert snake.head == GridPos(33, 31)

    app.run_phase(Phase.FIXED_UPDATE)
    assert snake.direction is Direction.LEFT
    assert snake.head == GridPos(32, 31)

    restarted: list[GameRestartedEvent] = []
    app.events.subscribe(GameRestartedEvent, restarted.append)
    commands.push(GameAction.RESTART)
    app.run_phase(Phase.PRE_UPDATE)

    assert session.phase is GamePhase.READY
    assert session.score == 0
    assert session.high_score == 1
    assert _get_snake(app).length == 3
    assert len(restarted) == 1
