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
| Progress toward goal | +5 × Δdist |
| Time penalty | −0.05 / step |
| Collision (dist < 0.6m) | −5.0 |
| Proxemics violation (dist < 1.0m) | −1.0 × (1 − dist) |
| Timeout (500 steps, no goal) | −10.0 |

## Results

Evaluated over 50 seeded episodes (deterministic, reproducible):

| Metric | SFM Baseline | DRL Agent |
|---|---|---|
| Success Rate | 100% | 92% |
| Avg Steps to Goal | 188.6 | 241.8 |
| Avg Collisions / Episode | 7.84 | 4.96 |
| Avg Proxemics Violations / Episode | 34.96 | 6.92 |

**Key finding:** DRL reduces collisions by **37%** and proxemics violations by **80%**, trading some speed and reliability for significantly safer navigation. The agent learns to detour around humans rather than push through them.

### Trajectory Comparison

![DRL Agent vs SFM Baseline — same environment, seed=42](comparison_static.png)

- **Left (DRL):** Takes a wide arc to avoid humans entirely — zero collisions but longer path
- **Right (SFM):** Near-straight path using physics rules — faster but violates personal space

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
pip install gymnasium stable-baselines3 matplotlib numpy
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
