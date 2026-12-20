"""Lightweight, game-agnostic micro-engine inspired by Bevy, EnTT, Esper, and Nystrom."""

from snake_engine.ecs import EntityId, World
from snake_engine.events import EventBus
from snake_engine.input_map import ActionMap, CommandQueue
from snake_engine.resources import ResourceRegistry
from snake_engine.scheduler import App, Phase, Plugin, SystemFn
from snake_engine.timestep import FixedTimestep

__all__ = [
    "ActionMap",
    "App",
    "CommandQueue",
    "EntityId",
    "EventBus",
    "FixedTimestep",
    "Phase",
    "Plugin",
    "ResourceRegistry",
    "SystemFn",
    "World",
]
