# SAMN — Socio-Adaptive Multi-Agent Navigation

Autonomous robot navigation through crowds using **Deep Reinforcement Learning (PPO)** compared against a **Social Force Model (SFM)** baseline. The robot learns to reach its goal while respecting human personal space — trained with proxemics-aware reward shaping.

## Approach

| Component | Details |
|---|---|
| **RL Algorithm** | PPO (Proximal Policy Optimization) via stable-baselines3 |
| **Environment** | Custom Gymnasium env with continuous action space |
| **Physics** | Social Force Model — goal attraction + human repulsion |
| **Observation** | 13-dim: agent pos/vel, relative goal, 3 nearest human positions |
| **Action** | 2D force vector ∈ [-1, 1]², scaled ×3.0 internally |
| **Training** | 500k timesteps, MLP policy [128, 128], VecNormalize |

### Reward Function

| Signal | Value |
|---|---|
| Goal reached | +200 |
| Progress toward goal | +7.5 × Δdist |
| Time penalty | −0.05 / step |
| Collision (dist < 0.6m) | −10.0 |
| Proxemics violation (dist < 0.75m) | −0.75 × (0.75 − dist) |
| Timeout (500 steps, no goal) | −10.0 |

## Results

Evaluated over 50 seeded episodes (deterministic, reproducible):

| Metric | SFM Baseline | DRL Agent |
|---|---|---|
| Success Rate | 100% | 100% |
| Avg Steps to Goal | 188.5 | 162.7 |
| Avg Collisions / Episode | 8.98 | 9.22 |
| Avg Proxemics Violations / Episode | 9.36 | 4.70 |

**Key finding:** DRL reaches the goal **14% faster** than SFM while reducing proxemics violations by **50%**. Collision rates are comparable. The agent learns efficient detour paths around humans rather than bulldozing through or fleeing to the boundary.

### Trajectory Comparison

![DRL Agent vs SFM Baseline — same environment, seed=42](comparison_static.png)

- **Left (DRL):** Takes a proportional arc below the crowd — 0 collisions, 149 steps
- **Right (SFM):** Physics-based path with wobble through humans — 7 collisions, 186 steps

### Reward Tuning Journey

The reward function was iteratively tuned across M3→M5 to balance safety vs efficiency:

| Version | Collision Penalty | Behavior | Collisions | Steps |
|---|---|---|---|---|
| M3 (original) | −5.0 | Wall-hugging, overly cautious | 4.96 | 242 |
| M5 attempt 1 | −3.0 | Bulldozes straight through | 10.5 | 139 |
| M5 attempt 2 | −4.0 | Still too aggressive | 12.0 | 135 |
| **M5 final** | **−10.0** | **Smart detours** | **9.2** | **163** |

## Project Structure

```
SAMN/
├── simulation.py          # SAMNenv (Gymnasium), Agent/Human classes, PPO training
├── evaluation.py          # Load trained model, run 50 episodes, report metrics
├── sfm_baseline.py        # SFM-only agent (no RL), same evaluation loop
├── visualize.py           # Side-by-side trajectory plot (PNG) + animated GIF
├── comparison_table.py    # Formatted DRL vs SFM comparison with auto-verdict
├── samn_ppo.zip           # Trained PPO model (500k steps)
├── samn_vecnormalize.pkl  # Observation normalization stats
├── comparison_static.png  # Trajectory comparison plot
└── comparison_animated.gif # Animated side-by-side visualization
```

## Setup

```bash
# Clone
git clone https://github.com/shlok-shinde/SAMN.git
cd SAMN

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install gymnasium stable-baselines3 matplotlib numpy tensorboard
```

## Usage

**Evaluate the trained DRL agent:**
```bash
python evaluation.py
```

**Run SFM baseline evaluation:**
```bash
python sfm_baseline.py
```

**Generate comparison table:**
```bash
python comparison_table.py
```

**Generate trajectory visualization (PNG + GIF):**
```bash
python visualize.py
```

**Retrain from scratch** (takes ~10 min):
```bash
python simulation.py
```

## Tech Stack

Python · NumPy · Matplotlib · OpenAI Gymnasium · stable-baselines3 (PPO) · PyTorch
