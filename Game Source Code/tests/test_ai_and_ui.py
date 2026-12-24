"""Tests for pure-NumPy RL model parity, Pause/Speed controls, Mode switching, and Game Over UI."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import pygame
import pytest
import torch

from snake_engine import App, Phase
from snake_game.adapters import HighScorePersistencePlugin, JsonHighScoreStore
from snake_game.ai import (
    CONTROL_MODES,
    NumpyPolicyBank,
    SnakeAiController,
    SnakeFeatureExtractor,
    get_control_mode,
)
from snake_game.config import GameConfig, GridConfig
from snake_game.domain import (
    DeathReason,
    Direction,
    FoodItem,
    GamePhase,
    GameSessionState,
    GridBounds,
    GridPos,
    SnakeBody,
    SnakeSimulationPlugin,
)
from snake_game.pygame_client import PygameClientPlugin
from snake_game.pygame_client.ui_state import slider_ratio_to_tps, tps_to_slider_ratio

_GAME_ROOT = Path(__file__).resolve().parent.parent
_RL_MODELS_DIR = _GAME_ROOT.parent / "RL" / "models"


def _setup_headless_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_mode_id: str = "human",
) -> tuple[App, PygameClientPlugin]:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    cfg = GameConfig(
        assets_dir=_GAME_ROOT / "Graphics",
        ai_models_path=_GAME_ROOT / "assets" / "ai_models.npz",
        highscore_path=tmp_path / "highscore.json",
        seed=42,
    )
    app = App()
    client = PygameClientPlugin(cfg, initial_mode_id=initial_mode_id)
    app.add_plugin(SnakeSimulationPlugin(cfg))
    app.add_plugin(HighScorePersistencePlugin(JsonHighScoreStore(cfg.highscore_path)))
    app.add_plugin(client)
    return app, client


def test_numpy_policy_matches_pytorch_checkpoints_exact_logits() -> None:
    """Every exported NumPy model must match original PyTorch SB3 logits within 1e-5."""
    from sb3_contrib import MaskablePPO
    from stable_baselines3 import PPO

    bank = NumpyPolicyBank(_GAME_ROOT / "assets" / "ai_models.npz")
    rng = np.random.default_rng(7)
    extractor = SnakeFeatureExtractor()
    bounds = GridBounds(32, 32)
    snake = SnakeBody(
        segments=deque([GridPos(16, 16), GridPos(15, 16), GridPos(14, 16), GridPos(13, 16)]),
        direction=Direction.RIGHT,
    )
    food = FoodItem(GridPos(21, 14))

    specs = [
        ("v1", _RL_MODELS_DIR / "ppo_snake.zip", False, get_control_mode("v1")),
        ("v2_untuned", _RL_MODELS_DIR / "ppo_snake_v2.zip", False, get_control_mode("v2_untuned")),
        ("v2_rand06", _RL_MODELS_DIR / "ppo_snake_best.zip", False, get_control_mode("v2_rand06")),
        ("v3", _RL_MODELS_DIR / "ppo_snake_v3.zip", False, get_control_mode("v3")),
        ("v4", _RL_MODELS_DIR / "ppo_snake_v4.zip", True, get_control_mode("v4")),
        ("v4_1", _RL_MODELS_DIR / "ppo_snake_v4_1.zip", True, get_control_mode("v4_1")),
        ("v5", _RL_MODELS_DIR / "ppo_snake_v5.zip", True, get_control_mode("v5")),
    ]

    for key, zip_path, is_maskable, mode_spec in specs:
        assert zip_path.exists(), f"Missing {zip_path}"
        cls = MaskablePPO if is_maskable else PPO
        sb3_model = cls.load(zip_path, device="cpu")
        sb3_model.policy.set_training_mode(False)

        # Sample both a real game observation and random inputs.
        obs_real, _ = extractor.build_observation_and_mask(mode_spec, bounds, snake, food)
        if isinstance(obs_real, dict):
            obs_rand = {
                "grid": rng.uniform(0.0, 1.0, size=obs_real["grid"].shape).astype(np.float32),
                "vec": rng.uniform(0.0, 1.0, size=obs_real["vec"].shape).astype(np.float32),
            }
        else:
            obs_rand = rng.uniform(0.0, 1.0, size=obs_real.shape).astype(np.float32)

        for obs in (obs_real, obs_rand):
            np_logits = bank.compute_logits(key, obs)
            with torch.no_grad():
                if isinstance(obs, dict):
                    obs_t = {
                        k: torch.as_tensor(v[None, ...], dtype=torch.float32)
                        for k, v in obs.items()
                    }
                else:
                    obs_t = torch.as_tensor(obs[None, ...], dtype=torch.float32)
                feat = sb3_model.policy.extract_features(obs_t)
                latent_pi = sb3_model.policy.mlp_extractor.forward_actor(feat)
                pt_raw_logits = sb3_model.policy.action_net(latent_pi).squeeze(0).cpu().numpy()

            max_err = float(np.max(np.abs(np_logits - pt_raw_logits)))
            assert max_err < 1e-5, f"{key} max raw logit diff={max_err}"


def test_slider_speed_mapping_roundtrip() -> None:
    assert slider_ratio_to_tps(0.0) == pytest.approx(1.0)
    assert slider_ratio_to_tps(1.0) == pytest.approx(500.0)
    ratio_6 = tps_to_slider_ratio(6.0)
    assert slider_ratio_to_tps(ratio_6) == pytest.approx(6.0, abs=0.2)


def test_pause_slider_and_manual_speed_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = _setup_headless_app(tmp_path, monkeypatch)
    app.startup()
    try:
        assert client._renderer is not None
        assert client._input_adapter is not None
        session = app.resources.require(GameSessionState)

        # Start moving in Human mode.
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_d))
        app.run_phase(Phase.INPUT)
        app.run_phase(Phase.PRE_UPDATE)
        assert session.phase is GamePhase.PLAYING
        ticks_before_pause = session.ticks

        # Press P to pause.
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p))
        app.run_phase(Phase.INPUT)
        assert client.ui_state.paused is True

        # W/A/S/D should be ignored while paused.
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w))
        app.run_phase(Phase.INPUT)
        app.run_phase(Phase.PRE_UPDATE)
        assert session.ticks == ticks_before_pause

        # Click slider track near the middle (should smoothly change speed > 1 and < 500).
        track = client._renderer.pause_layout.slider_track_rect
        pygame.event.post(
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN,
                button=1,
                pos=(track.centerx, track.centery),
            )
        )
        pygame.event.post(
            pygame.event.Event(
                pygame.MOUSEBUTTONUP,
                button=1,
                pos=(track.centerx, track.centery),
            )
        )
        app.run_phase(Phase.INPUT)
        assert 15.0 <= client.ui_state.ticks_per_second <= 35.0
        assert client._timestep.step_seconds == pytest.approx(1.0 / client.ui_state.ticks_per_second)

        # Focus manual speed box, clear, type "250", press Return.
        inp_center = client._renderer.pause_layout.speed_input_rect.center
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=inp_center))
        app.run_phase(Phase.INPUT)
        assert client.ui_state.speed_input_focused is True

        for _ in range(len(client.ui_state.speed_input_text)):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE, unicode=""))
        # Typing 'p' while focused must NOT unpause or pollute input.
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p, unicode="p"))
        for ch, key in (("2", pygame.K_2), ("5", pygame.K_5), ("0", pygame.K_0)):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, unicode=ch))
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, unicode="\r"))
        app.run_phase(Phase.INPUT)

        assert client.ui_state.paused is True
        assert client.ui_state.ticks_per_second == pytest.approx(250.0)
        assert client.ui_state.speed_input_focused is False
        assert client._timestep.step_seconds == pytest.approx(1.0 / 250.0)

        # Clicking Pause HUD button next to Restart resumes cleanly.
        pause_btn_center = client._input_adapter._hud.pause_button_rect.center
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pause_btn_center))
        app.run_phase(Phase.INPUT)
        assert client.ui_state.paused is False
    finally:
        app.shutdown()


def test_switching_mode_mid_play_restarts_and_runs_ai(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = _setup_headless_app(tmp_path, monkeypatch, initial_mode_id="human")
    app.startup()
    try:
        assert client._renderer is not None
        session = app.resources.require(GameSessionState)

        # Advance human game by several ticks.
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_d))
        app.run_phase(Phase.INPUT)
        app.run_phase(Phase.PRE_UPDATE)
        app.run_phase(Phase.FIXED_UPDATE)
        app.run_phase(Phase.FIXED_UPDATE)
        assert session.ticks >= 3

        # Open HUD dropdown and select AI v4.1 + Loop Breaker mid-play.
        assert client._input_adapter is not None
        hud = client._input_adapter._hud
        pygame.event.post(
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=hud.mode_button_rect.center)
        )
        app.run_phase(Phase.INPUT)
        assert client.ui_state.mode_dropdown_open is True

        ai_item_center = hud.mode_dropdown_item_rects["v4_1_lb"].center
        pygame.event.post(
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=ai_item_center)
        )
        app.run_phase(Phase.INPUT)
        app.run_phase(Phase.PRE_UPDATE)

        # Choosing a mode mid-play restarted the session cleanly and selected the AI.
        assert client.ui_state.active_mode_id == "v4_1_lb"
        assert client.ui_state.mode_dropdown_open is False
        assert session.phase is GamePhase.READY
        assert session.score == 0
        assert session.ticks == 0

        # Step AI ticks via client._step_ai_tick and confirm every AI mode executes validly.
        client._step_ai_tick(app, session)
        assert session.phase in (GamePhase.PLAYING, GamePhase.GAME_OVER)
        assert session.ticks == 1

        # Verify every listed AI mode can step cleanly without runtime errors.
        for mode in CONTROL_MODES:
            if not mode.is_ai:
                continue
            client.select_mode(app, mode.id)
            app.run_phase(Phase.PRE_UPDATE)
            assert session.phase is GamePhase.READY
            client._step_ai_tick(app, session)
            assert session.ticks == 1
    finally:
        app.shutdown()


def test_game_over_never_auto_restarts_and_card_button_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = _setup_headless_app(tmp_path, monkeypatch, initial_mode_id="human")
    app.startup()
    try:
        assert client._renderer is not None
        session = app.resources.require(GameSessionState)

        # Drive straight into right border wall until GAME_OVER.
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_d))
        app.run_phase(Phase.INPUT)
        app.run_phase(Phase.PRE_UPDATE)
        for _ in range(30):
            if session.phase is GamePhase.GAME_OVER:
                break
            app.run_phase(Phase.FIXED_UPDATE)

        assert session.phase is GamePhase.GAME_OVER
        assert session.death_reason is DeathReason.WALL_COLLISION
        death_ticks = session.ticks

        # Extra FIXED_UPDATE / RENDER cycles must NOT auto-restart the game.
        for _ in range(10):
            app.run_phase(Phase.FIXED_UPDATE)
            app.run_phase(Phase.RENDER)
        assert session.phase is GamePhase.GAME_OVER
        assert session.ticks == death_ticks

        # Clicking the Game Over card's Restart button restarts manually.
        card_btn = client._renderer.game_over_layout.restart_button_rect.center
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=card_btn))
        app.run_phase(Phase.INPUT)
        app.run_phase(Phase.PRE_UPDATE)
        assert session.phase is GamePhase.READY
        assert session.score == 0
        assert session.ticks == 0
    finally:
        app.shutdown()


def test_wasd_turn_executes_immediately_without_waiting_for_next_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = _setup_headless_app(tmp_path, monkeypatch, initial_mode_id="human")
    app.startup()
    try:
        session = app.resources.require(GameSessionState)
        _, snake = next(app.world.query_one(SnakeBody))

        # Start from READY with a tiny dt (< 1/6 s): moves 1 tile RIGHT immediately, no double-step.
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_d))
        client.step_live_frame(app, 0.008)
        assert session.phase is GamePhase.PLAYING
        assert session.ticks == 1
        assert snake.direction is Direction.RIGHT

        # Next tiny frame without turn key does NOT tick yet (speed stays 6 t/s).
        client.step_live_frame(app, 0.008)
        assert session.ticks == 1

        # Pressing W (perpendicular turn) executes UP immediately on that exact 8ms frame.
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w))
        client.step_live_frame(app, 0.008)
        assert snake.direction is Direction.UP
        assert session.ticks == 2
    finally:
        app.shutdown()
