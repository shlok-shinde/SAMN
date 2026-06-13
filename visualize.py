from simulation import SAMNenv
from sfm_baseline import sfm_action
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

SEED = 42

dummy_env = DummyVecEnv([lambda: SAMNenv(num_humans=3)])
vec_normalize = VecNormalize.load("samn_vecnormalize.pkl", dummy_env)
vec_normalize.training = False
vec_normalize.norm_reward = False
model = PPO.load("samn_ppo.zip")

def drl_action(obs):
  norm_obs = vec_normalize.normalize_obs(obs.reshape(1, -1))
  action, _ = model.predict(norm_obs, deterministic=True)
  return action[0]


def run_episode(env, action_fn, seed):
  obs, _ = env.reset(seed=seed)

  agent_positions = [env.agent.position.copy()]
  human_positions = [[h.position.copy() for h in env.humans]]
  collision_flags = []
  proxemics_flags = []
  collisions = 0
  proxemics_violations = 0
  success = False

  for step in range(env.max_steps):
    action = action_fn(obs)
    obs, reward, done, truncated, info = env.step(action)

    agent_positions.append(env.agent.position.copy())
    human_positions.append([h.position.copy() for h in env.humans])

    col = info["collision"]
    prox = info["proxemics_violation"]
    collision_flags.append(col)
    proxemics_flags.append(prox)
    if col: collisions += 1
    if prox: proxemics_violations += 1
    if info["goal_reached"]: success = True
    if done or truncated: break

  return {
    "agent_pos": np.array(agent_positions),
    "human_pos": human_positions,        # list of lists of arrays
    "collision_flags": collision_flags,
    "proxemics_flags": proxemics_flags,
    "collisions": collisions,
    "proxemics_violations": proxemics_violations,
    "success": success,
    "steps": len(agent_positions) - 1,
  }


print("Running DRL agent...")
drl_env = SAMNenv(num_humans=3)
drl_result = run_episode(drl_env, drl_action, SEED)

print("Running SFM agent...")
sfm_env = SAMNenv(num_humans=3)
sfm_result = run_episode(sfm_env, sfm_action, SEED)


fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("DRL Agent vs SFM Baseline — Same Environment (seed=42)", fontsize=14, fontweight="bold")

for ax, result, title, color in [
  (axes[0], drl_result, "DRL Agent (PPO)", "#2196F3"),
  (axes[1], sfm_result, "SFM Baseline", "#FF9800"),
]:
  ax.set_xlim(-0.5, 12.5)
  ax.set_ylim(-3.5, 3.5)
  ax.set_aspect("equal")
  ax.set_xlabel("x (m)")
  ax.set_ylabel("y (m)")
  ax.grid(True, alpha=0.3)

  rect = plt.Rectangle((0, -3), 12, 6, fill=False, edgecolor="gray", linewidth=1.5, linestyle="--")
  ax.add_patch(rect)

  ax.plot(10, 0, marker="*", color="gold", markersize=20, zorder=5, markeredgecolor="black", markeredgewidth=0.5)
  ax.annotate("GOAL", (10, 0), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=8, fontweight="bold", color="goldenrod")

  ax.plot(0, 0, marker="s", color="green", markersize=10, zorder=5, markeredgecolor="black")
  ax.annotate("START", (0, 0), textcoords="offset points", xytext=(0, -16), ha="center", fontsize=8, fontweight="bold", color="green")

  initial_humans = result["human_pos"][0]
  for j, h in enumerate(initial_humans):
    circle = plt.Circle(h, 0.3, color="red", alpha=0.3, zorder=3)
    ax.add_patch(circle)
    ax.plot(h[0], h[1], "x", color="red", markersize=8, zorder=4)

  path = result["agent_pos"]
  ax.plot(path[:, 0], path[:, 1], color=color, linewidth=1.5, alpha=0.7, zorder=2)
  ax.plot(path[0, 0], path[0, 1], "o", color=color, markersize=6, zorder=4)
  ax.plot(path[-1, 0], path[-1, 1], "D", color=color, markersize=6, zorder=4)
  for i, col in enumerate(result["collision_flags"]):
    if col:
      ax.plot(path[i+1, 0], path[i+1, 1], "x", color="red", markersize=10, markeredgewidth=2, zorder=5)

  status = "✓ Goal Reached" if result["success"] else "✗ Truncated"
  stats_text = (
    f"{status}\n"
    f"Steps: {result['steps']}\n"
    f"Collisions: {result['collisions']}\n"
    f"Proxemics: {result['proxemics_violations']}"
  )
  ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
          verticalalignment="top", fontfamily="monospace",
          bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))

  ax.set_title(title, fontsize=12, fontweight="bold", color=color)

plt.tight_layout()
plt.savefig("comparison_static.png", dpi=150, bbox_inches="tight")
print("Saved: comparison_static.png")


print("Generating animated GIF (this may take a minute)...")

max_frames = max(drl_result["steps"], sfm_result["steps"])
frame_step = max(1, max_frames // 200)
frame_indices = list(range(0, max_frames + 1, frame_step))
if frame_indices[-1] != max_frames:
  frame_indices.append(max_frames)

fig_anim, axes_anim = plt.subplots(1, 2, figsize=(16, 6))
fig_anim.suptitle("DRL Agent vs SFM Baseline", fontsize=14, fontweight="bold")

def draw_frame(ax, result, frame, title, color):
  ax.clear()
  ax.set_xlim(-0.5, 12.5)
  ax.set_ylim(-3.5, 3.5)
  ax.set_aspect("equal")
  ax.set_xlabel("x (m)")
  ax.set_ylabel("y (m)")
  ax.grid(True, alpha=0.3)

  rect = plt.Rectangle((0, -3), 12, 6, fill=False, edgecolor="gray", linewidth=1.5, linestyle="--")
  ax.add_patch(rect)

  ax.plot(10, 0, marker="*", color="gold", markersize=20, zorder=5, markeredgecolor="black", markeredgewidth=0.5)
  t = min(frame, result["steps"])

  humans = result["human_pos"][t]
  for h in humans:
    circle = plt.Circle(h, 0.3, color="red", alpha=0.4, zorder=3)
    ax.add_patch(circle)
    ax.plot(h[0], h[1], "o", color="darkred", markersize=4, zorder=4)

  path = result["agent_pos"][:t+1]
  ax.plot(path[:, 0], path[:, 1], color=color, linewidth=1.2, alpha=0.4, zorder=2)

  agent_circle = plt.Circle(path[-1], 0.3, color=color, alpha=0.7, zorder=5)
  ax.add_patch(agent_circle)

  # Cumulative stats up to this frame
  cols = sum(result["collision_flags"][:t])
  proxs = sum(result["proxemics_flags"][:t])
  finished = t >= result["steps"]
  status = ("✓ DONE" if result["success"] else "✗ TRUNC") if finished else f"Step {t}"

  ax.set_title(f"{title}  |  {status}  |  Col: {cols}  Prox: {proxs}", fontsize=10, fontweight="bold")

def animate(i):
  frame = frame_indices[i]
  draw_frame(axes_anim[0], drl_result, frame, "DRL (PPO)", "#2196F3")
  draw_frame(axes_anim[1], sfm_result, frame, "SFM Baseline", "#FF9800")

anim = animation.FuncAnimation(fig_anim, animate, frames=len(frame_indices), interval=50, repeat=False)
anim.save("comparison_animated.gif", writer="pillow", fps=20)
print("Saved: comparison_animated.gif")

plt.close("all")
print("Done!")
