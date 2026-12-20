# Reinforcement Learning Reference Guide for Game AI

A living reference distilled from foundational RL textbooks, landmark papers, official documentation (via Context7), and top open-source game AI repositories.

---

## 1. Foundational Books & Websites

| Source | Key Contributions & Takeaways |
| :--- | :--- |
| **Sutton & Barto — *Reinforcement Learning: An Introduction* (2nd ed., 2018)** | Formalizes **MDPs** $(S, A, P, R, \gamma)$, Bellman optimality equations, Temporal-Difference learning (SARSA, Q-learning), eligibility traces, and the **Policy Gradient Theorem**. Essential for understanding discounting ($\gamma$), exploration vs. exploitation, and bootstrapping vs. Monte Carlo returns. |
| **OpenAI — *Spinning Up in Deep RL*** | Clear derivation and code intuition for **VPG, TRPO, PPO-Clip, DDPG, TD3, SAC**, and **Generalized Advantage Estimation (GAE)**. Emphasizes monitoring KL divergence, entropy collapse, and explained variance. |
| **Farama Foundation — *Gymnasium Documentation*** | Official standard for single-agent RL environments: `Env.reset(seed, options) -> (obs, info)`, `Env.step(action) -> (obs, reward, terminated, truncated, info)`, `metadata["render_modes"]` / `render_fps`, `super().reset(seed=seed)` PRNG seeding (`self.np_random`), and strict separation of `terminated` (terminal win/death) vs. `truncated` (timeout/starvation). |
| **DLR-RM — *Stable-Baselines3 Guide & RL Tips and Tricks*** | Practical engineering checklist: validate with `check_env(env)`, verify random rollouts, keep rewards bounded/well-scaled, normalize observations (`[0, 1]` or `VecNormalize`), distinguish `terminated` vs. `truncated` so value bootstrapping remains unbiased, and prefer `device="cpu"` + vectorized envs (`SubprocVecEnv` / `DummyVecEnv`) for `MlpPolicy` PPO. |

---

## 2. Landmark Papers

1. **Mnih et al. (2013 / *Nature* 2015) — *Playing Atari with Deep Reinforcement Learning (DQN)***
   - Stabilized off-policy value learning with **Experience Replay** (breaking temporal correlation) and a **Target Network** (preventing moving-target divergence).
2. **Schulman et al. (2015) — *High-Dimensional Continuous Control Using Generalized Advantage Estimation (GAE)***
   - Blends $n$-step TD residuals with parameter $\lambda \in [0, 1]$ to control the bias-variance trade-off in advantage estimates $A_t^{\text{GAE}(\gamma, \lambda)}$.
3. **Schulman et al. (2017) — *Proximal Policy Optimization Algorithms (PPO)***
   - Replaced TRPO's expensive second-order constraint with the **clipped surrogate objective**:
     $$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]$$
   - First-order Adam optimization with reliable monotonic improvement.
4. **Ng, Harada & Russell (1999) — *Policy Invariance Under Reward Transformations (Potential-Based Reward Shaping)***
   - Proves that shaping $F(s, s') = \gamma \Phi(s') - \Phi(s)$ preserves optimal policies without reward-hacking loops. When using dense step shaping (e.g., `+0.1` closer / `-0.1` farther from food), a **starvation truncation limit** (e.g., `100 * snake_length` steps without eating) is crucial to prevent agents from stalling or looping indefinitely.

---

## 3. Notable Open-Source RL Game Repositories

- **`dlr-rm/stable-baselines3`** — Reference PyTorch implementations of PPO, DQN, A2C, SAC, TD3, `check_env`, `EvalCallback`, `Monitor`, and TensorBoard integration.
- **`dlr-rm/rl-baselines3-zoo`** — Training harness, tuned hyperparameter presets, Optuna hyperparameter search, and evaluation/plotting scripts.
- **`vwxyzwan/cleanrl`** — Clean single-file implementations (`ppo.py`, `dqn.py`) ideal for inspecting exact update loops, GAE computation, and architecture tweaks.
- **`linyiLYi/snake-ai`** — Popular Snake AI using Gymnasium + Stable-Baselines3 (`MlpPolicy` vs. `CnnPolicy`) with TensorBoard tracking.
- **`buibaogianguyen/snake_game_RL_agent`** — Direct comparison of DQN vs. PPO on grid-based Snake.
- **`ryankrumenacker/snake-game-RL-project`** — Stable-Baselines3 PPO Snake pipeline with checkpointed training stages (200k / 500k / 1M steps).
- **`PufferAI/PufferLib` & `sail-sg/envpool`** — High-throughput shared-memory / C++ vectorized environment engines for scaling Python/C simulations to millions of steps per second.

---

## 4. Snake RL Architecture Best Practices

### State Representation (`11`-dim `np.float32` Feature Vector)
Relative ego-centric features generalize dramatically faster than raw `32×32×3` pixels for an MLP:
1. **3 Danger Flags** (immediate 1-tile collision check for wall or body):
   - `[danger_straight, danger_right, danger_left]`
2. **4 One-Hot Current Direction Flags**:
   - `[dir_left, dir_right, dir_up, dir_down]`
3. **4 Food-Relative Direction Flags**:
   - `[food_left, food_right, food_up, food_down]`

> **Note on self-collision lookahead:** If the cell in front of the snake is its current tail tip and the snake is **not** growing on the next step (`pending_growth == 0` and the cell is not food), that cell will be vacated simultaneously, so it is safe—matching our domain `check_self_collision` rule.

### Relative Action Space (`Discrete(3)`)
- `0` = Keep going **straight**
- `1` = Turn **right** (90° clockwise)
- `2` = Turn **left** (90° counter-clockwise)
- Relative actions eliminate illegal 180° self-reversals by construction and share rotational symmetry across all 4 headings.

### Terminated vs. Truncated (Gymnasium v0.26+ Contract)
- **`terminated = True`**: Natural game end (wall collision, self-collision, or filling the board).
- **`truncated = True`**: Episode cut short by starvation timer (`steps_since_last_apple >= 100 * snake_length`), returning `-5.0` reward so PPO bootstraps correctly from the timeout flag.

---

## 5. Additional Tools & Libraries for Future Expansion

| Library / Tool | Purpose in Future Upgrades |
| :--- | :--- |
| **`sb3-contrib`** | Adds **`MaskablePPO`** (masking unsafe/looping moves), **`RecurrentPPO` (LSTM/PPO)** (essential when partial 11-feature state isn't enough to avoid long-body traps!), and **`QR-DQN`**. |
| **`optuna` + `optuna-dashboard`** | Automated Bayesian hyperparameter tuning (learning rate, `n_steps`, `ent_coef`, `gamma`, network width). |
| **`SubprocVecEnv` / `make_vec_env`** | Run 4–16 parallel headless `SnakeEnv` instances across CPU cores to speed up PPO rollouts 4–10×. |
| **`EvalCallback` & `CheckpointCallback`** | Periodically evaluate `deterministic=True` and save `best_model.zip` separately from the final step checkpoint. |
| **`tensorboard`** | Inspect `rollout/ep_rew_mean`, `rollout/ep_len_mean`, `train/entropy_loss`, `train/approx_kl`, and `train/explained_variance`. |
| **`onnx` / `onnxruntime`** | Export trained `MlpPolicy` (`OnnxableSB3Policy`) for lightweight, framework-free inference. |
| **Grid / CNN Observation Upgrade** | For long-snake planning (length > 50 on `32×32`), upgrade from the 11-dim vector to a multi-channel `32×32` local/global grid or flood-fill / tail-reachability heuristic features + `RecurrentPPO` / `CnnPolicy`. |
