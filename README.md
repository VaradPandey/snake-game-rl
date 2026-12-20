# Classic Snake & Reinforcement Learning AI

A modular, decoupled **Snake** implementation in `pygame-ce` paired with a **Proximal Policy Optimization (PPO)** reinforcement learning agent (`Gymnasium` + `Stable-Baselines3`).

## Project Layout

- `Game Source Code/` — Headless ECS/Plugin simulation (`snake_engine/`, `snake_game/domain/`), `pygame-ce` client (`snake_game/pygame_client/`), JSON high-score persistence, and `pytest` suite.
- `RL/` — `SnakeEnv` (`Discrete(3)` relative actions, `35`-dim 8-raycast + 3-way BFS flood-fill observation), `check_env.py`, `train.py`, `watch.py`, trained PPO checkpoints (`models/`), TensorBoard logs (`logs/`), and `RL_REFERENCE.md`.
- `Explanation Material/` — Detailed plain-English and technical PDF guides (`Snake_AI_RL_Complete_Guide.pdf` and `Tools_Architecture_and_Code_Reference.pdf`) with real TensorBoard curves and evaluation results.

## Quick Start

```powershell
# Play the game manually (WASD + clickable Restart)
.\.venv\Scripts\python.exe ".\Game Source Code\main.py"

# Watch the trained PPO v2 agent play (Mean score: 116.1, Max: 161)
cd RL
..\.venv\Scripts\python.exe watch.py
```
