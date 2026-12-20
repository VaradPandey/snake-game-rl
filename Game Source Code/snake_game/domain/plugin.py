"""SnakeSimulationPlugin: pure headless game simulation registered onto snake_engine.App."""

from __future__ import annotations

import random

from snake_engine import App, CommandQueue, EntityId, Phase
from snake_game.config import GameConfig
from snake_game.domain.components import (
    FoodItem,
    GameSessionState,
    GridBounds,
    RngResource,
    SnakeBody,
    TurnBuffer,
)
from snake_game.domain.events import (
    AppleEatenEvent,
    AppleSpawnedEvent,
    GameOverEvent,
    GameRestartedEvent,
    HighScoreUpdatedEvent,
    ScoreChangedEvent,
    SnakeMovedEvent,
)
from snake_game.domain.rules import (
    check_self_collision,
    create_initial_snake_segments,
    is_within_bounds,
    pick_random_free_cell,
    try_queue_direction,
)
from snake_game.domain.types import DeathReason, Direction, GameAction, GamePhase, GridPos


class SnakeSimulationPlugin:
    """Owns all deterministic Snake rules without any dependency on UI or rendering."""

    def __init__(self, config: GameConfig, initial_high_score: int = 0) -> None:
        self._config = config
        self._initial_high_score = initial_high_score
        self._snake_entity: EntityId | None = None
        self._food_entity: EntityId | None = None

    def build(self, app: App) -> None:
        app.resources.insert(self._config)
        app.resources.insert(GridBounds(self._config.grid.width, self._config.grid.height))
        app.resources.insert(GameSessionState(high_score=self._initial_high_score))
        app.resources.insert(RngResource(random.Random(self._config.seed)))
        if not app.resources.contains(CommandQueue):
            app.resources.insert(CommandQueue[GameAction]())

        app.add_system(Phase.STARTUP, self._startup_system, priority=0)
        app.add_system(Phase.PRE_UPDATE, self._process_actions_system, priority=0)
        app.add_system(Phase.FIXED_UPDATE, self._step_simulation_system, priority=0)

    def _startup_system(self, app: App) -> None:
        self.reset_session(app, emit_event=False)

    def reset_session(self, app: App, *, emit_event: bool = True) -> None:
        """Reset entities and session state for a fresh run while preserving high score."""
        bounds = app.resources.require(GridBounds)
        session = app.resources.require(GameSessionState)
        rng_res = app.resources.require(RngResource)
        commands: CommandQueue[GameAction] = app.resources.require(CommandQueue)

        commands.clear()
        app.world.clear()

        segments = create_initial_snake_segments(bounds, self._config.grid.initial_length)
        snake = SnakeBody(segments=segments, direction=Direction.RIGHT, pending_growth=0)
        turn_buffer = TurnBuffer()
        self._snake_entity = app.world.spawn(snake, turn_buffer)

        occupied = set(segments)
        apple_pos = pick_random_free_cell(bounds, occupied, rng_res.rng)
        if apple_pos is None:
            apple_pos = GridPos(0, 0)
        self._food_entity = app.world.spawn(FoodItem(position=apple_pos))

        session.phase = GamePhase.READY
        session.score = 0
        session.death_reason = DeathReason.NONE
        session.ticks = 0

        if emit_event:
            app.events.emit(GameRestartedEvent(high_score=session.high_score))
            app.events.emit(ScoreChangedEvent(score=0, high_score=session.high_score))
            app.events.emit(AppleSpawnedEvent(position=apple_pos))

    def _process_actions_system(self, app: App) -> None:
        commands: CommandQueue[GameAction] = app.resources.require(CommandQueue)
        actions = commands.pop_all()
        if not actions:
            return

        session = app.resources.require(GameSessionState)
        snake, turn_buffer = self._get_snake_and_buffer(app)

        for action in actions:
            if action is GameAction.QUIT:
                app.stop()
                return

            if action is GameAction.RESTART:
                self.reset_session(app, emit_event=True)
                snake, turn_buffer = self._get_snake_and_buffer(app)
                continue

            target_dir = action.to_direction()
            if target_dir is None:
                continue

            if session.phase is GamePhase.READY:
                # Start moving immediately on the first valid non-reversing directional input.
                if not target_dir.is_opposite(snake.direction):
                    if target_dir is not snake.direction:
                        try_queue_direction(turn_buffer, snake.direction, target_dir)
                    session.phase = GamePhase.PLAYING
                    self._advance_one_tick(app)
            elif session.phase is GamePhase.PLAYING:
                try_queue_direction(turn_buffer, snake.direction, target_dir)

    def _step_simulation_system(self, app: App) -> None:
        session = app.resources.require(GameSessionState)
        if session.phase is not GamePhase.PLAYING:
            return
        self._advance_one_tick(app)

    def _advance_one_tick(self, app: App) -> None:
        bounds = app.resources.require(GridBounds)
        session = app.resources.require(GameSessionState)
        rng_res = app.resources.require(RngResource)
        snake, turn_buffer = self._get_snake_and_buffer(app)
        food = self._get_food(app)

        if turn_buffer.pending:
            snake.direction = turn_buffer.pending.popleft()

        next_head = snake.head.moved(snake.direction)
        session.ticks += 1

        if not is_within_bounds(next_head, bounds):
            self._finish_game(app, session, DeathReason.WALL_COLLISION, won=False)
            return

        ate_apple = food is not None and next_head == food.position
        will_grow = ate_apple or snake.pending_growth > 0

        if check_self_collision(next_head, snake.segments, will_grow=will_grow):
            self._finish_game(app, session, DeathReason.SELF_COLLISION, won=False)
            return

        snake.segments.appendleft(next_head)
        if ate_apple:
            snake.pending_growth += 1

        if snake.pending_growth > 0:
            snake.pending_growth -= 1
        else:
            snake.segments.pop()

        app.events.emit(SnakeMovedEvent(head=next_head, ate_apple=ate_apple))

        if ate_apple and food is not None:
            session.score += 1
            if session.score > session.high_score:
                session.high_score = session.score
                app.events.emit(HighScoreUpdatedEvent(high_score=session.high_score))

            app.events.emit(
                AppleEatenEvent(
                    position=next_head,
                    new_score=session.score,
                    new_length=snake.length,
                )
            )
            app.events.emit(
                ScoreChangedEvent(score=session.score, high_score=session.high_score)
            )

            next_apple = pick_random_free_cell(bounds, set(snake.segments), rng_res.rng)
            if next_apple is None:
                if self._food_entity is not None:
                    app.world.despawn(self._food_entity)
                    self._food_entity = None
                self._finish_game(app, session, DeathReason.NONE, won=True)
            else:
                food.position = next_apple
                app.events.emit(AppleSpawnedEvent(position=next_apple))

    def _finish_game(
        self,
        app: App,
        session: GameSessionState,
        reason: DeathReason,
        *,
        won: bool,
    ) -> None:
        session.phase = GamePhase.WON if won else GamePhase.GAME_OVER
        session.death_reason = reason
        app.events.emit(
            GameOverEvent(
                reason=reason,
                final_score=session.score,
                high_score=session.high_score,
                won=won,
            )
        )

    def _get_snake_and_buffer(self, app: App) -> tuple[SnakeBody, TurnBuffer]:
        if self._snake_entity is None:
            raise RuntimeError("Snake entity has not been initialized.")
        return (
            app.world.require_component(self._snake_entity, SnakeBody),
            app.world.require_component(self._snake_entity, TurnBuffer),
        )

    def _get_food(self, app: App) -> FoodItem | None:
        if self._food_entity is None or not app.world.is_alive(self._food_entity):
            return None
        return app.world.get_component(self._food_entity, FoodItem)
