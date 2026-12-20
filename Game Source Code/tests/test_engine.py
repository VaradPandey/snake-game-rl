"""Unit tests for the reusable snake_engine primitives."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from snake_engine import (
    ActionMap,
    App,
    CommandQueue,
    EventBus,
    FixedTimestep,
    Phase,
    ResourceRegistry,
    World,
)


@dataclass
class Pos:
    x: int
    y: int


@dataclass
class Vel:
    dx: int
    dy: int


def test_world_ecs_lifecycle_and_queries() -> None:
    world = World()
    e1 = world.spawn(Pos(1, 2), Vel(3, 4))
    e2 = world.spawn(Pos(5, 6))

    assert world.is_alive(e1)
    assert world.require_component(e1, Pos) == Pos(1, 2)
    assert world.get_component(e2, Vel) is None

    both = list(world.query(Pos, Vel))
    assert len(both) == 1
    assert both[0][0] == e1

    world.despawn(e1)
    assert not world.is_alive(e1)
    assert list(world.query(Pos, Vel)) == []

    with pytest.raises(KeyError):
        world.add_component(e1, Pos(0, 0))


def test_event_bus_fifo_and_unsubscribe() -> None:
    bus = EventBus()
    received: list[str] = []

    def handler(ev: str) -> None:
        received.append(ev)

    bus.subscribe(str, handler)
    bus.emit("first")
    bus.emit("second")
    assert received == []

    flushed = bus.flush()
    assert flushed == ["first", "second"]
    assert received == ["first", "second"]

    bus.unsubscribe(str, handler)
    bus.emit_now("ignored")
    assert received == ["first", "second"]


def test_resource_registry_and_app_phase_priority() -> None:
    reg = ResourceRegistry()
    reg.insert("hello", key_type=str)
    assert reg.require(str) == "hello"

    app = App()
    order: list[str] = []
    app.add_system(Phase.PRE_UPDATE, lambda _a: order.append("late"), priority=10)
    app.add_system(Phase.PRE_UPDATE, lambda _a: order.append("early"), priority=-5)
    app.add_system(Phase.PRE_UPDATE, lambda _a: order.append("mid"), priority=0)
    app.run_phase(Phase.PRE_UPDATE)
    assert order == ["early", "mid", "late"]


def test_fixed_timestep_clamps_spiral_of_death() -> None:
    ts = FixedTimestep(step_seconds=0.1, max_frame_seconds=0.25)
    assert ts.advance(0.05) == 0
    assert pytest.approx(ts.alpha, rel=1e-6) == 0.5
    assert ts.advance(0.10) == 1
    assert ts.total_steps == 1
    # A huge 5-second stall is clamped to 0.25s (+0.05s leftover = 0.30s -> 3 steps).
    assert ts.advance(5.0) == 3
    ts.reset()
    assert ts.accumulator == 0.0


def test_action_map_and_command_queue() -> None:
    amap: ActionMap[str] = ActionMap({119: "UP"})
    amap.bind(115, "DOWN")
    assert amap.resolve(119) == "UP"
    assert amap.resolve(115) == "DOWN"
    amap.unbind(115)
    assert amap.resolve(115) is None

    queue: CommandQueue[str] = CommandQueue(max_size=2)
    queue.push("A")
    queue.push("B")
    queue.push("C")
    assert queue.pop_all() == ["B", "C"]
    assert len(queue) == 0
