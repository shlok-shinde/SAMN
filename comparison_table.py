from simulation import SAMNenv
from sfm_baseline import sfm_action
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

N_EPISODES = 50
BASE_SEED = 1000

dummy_env = DummyVecEnv([lambda: SAMNenv(num_humans=3)])
vec_normalize = VecNormalize.load("samn_vecnormalize.pkl", dummy_env)
vec_normalize.training = False
vec_normalize.norm_reward = False
model = PPO.load("samn_ppo.zip")

def drl_action(obs):
  norm_obs = vec_normalize.normalize_obs(obs.reshape(1, -1))
  action, _ = model.predict(norm_obs, deterministic=True)
  return action[0]

# Episode runner
def run_episodes(action_fn, use_vec_env=False, n=N_EPISODES):
  results = []
  if use_vec_env:
    eval_env = DummyVecEnv([lambda: SAMNenv(num_humans=3)])
    eval_env = VecNormalize.load("samn_vecnormalize.pkl", eval_env)
    eval_env.training = False
    eval_env.norm_reward = False
    max_steps = eval_env.get_attr("max_steps")[0]
  else:
    env = SAMNenv(num_humans=3)
    max_steps = env.max_steps

  for ep in range(n):
    seed = BASE_SEED + ep
    if use_vec_env:
      eval_env.seed(seed)
      obs = eval_env.reset()
    else:
      obs, _ = env.reset(seed=seed)

    steps = 0
    total_reward = 0.0
    collisions = 0
    proxemics = 0
    success = False

    for i in range(max_steps):
      if use_vec_env:
        action, _ = model.predict(obs, deterministic=True)
        obs, rewards, done, info = eval_env.step(action)
        total_reward += rewards[0]
        steps += 1
        if info[0]["collision"]: collisions += 1
        if info[0]["proxemics_violation"]: proxemics += 1
        if info[0]["goal_reached"]: success = True
        if done[0]: break
      else:
        action = action_fn(obs)
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if info["collision"]: collisions += 1
        if info["proxemics_violation"]: proxemics += 1
        if info["goal_reached"]: success = True
        if done or truncated: break

    results.append({
      "success": success,
      "steps": steps,
      "total_reward": total_reward,
      "collisions": collisions,
      "proxemics": proxemics,
    })
  return results

# Evaluations
print(f"Evaluating DRL agent ({N_EPISODES} episodes)...")
drl_results = run_episodes(None, use_vec_env=True)

print(f"Evaluating SFM baseline ({N_EPISODES} episodes)...")
sfm_results = run_episodes(sfm_action, use_vec_env=False)

# Stats
def compute_stats(results):
  successes = [r for r in results if r["success"]]
  return {
    "success_rate": np.mean([r["success"] for r in results]),
    "avg_steps": np.mean([r["steps"] for r in successes]) if successes else float("nan"),
    "avg_collisions": np.mean([r["collisions"] for r in results]),
    "avg_proxemics": np.mean([r["proxemics"] for r in results]),
    "avg_reward": np.mean([r["total_reward"] for r in results]),
    "min_steps": min([r["steps"] for r in successes]) if successes else float("nan"),
    "max_steps": max([r["steps"] for r in successes]) if successes else float("nan"),
  }

drl = compute_stats(drl_results)
sfm = compute_stats(sfm_results)

print("\n" + "=" * 62)
print("        SAMN — DRL Agent vs SFM Baseline Comparison")
print(f"                   ({N_EPISODES} episodes each)")
print("=" * 62)

header = f"{'Metric':<32} {'DRL (PPO)':>12} {'SFM':>12}"
divider = "-" * 62

print(header)
print(divider)
print(f"{'Success Rate':<32} {drl['success_rate']:>11.0%} {sfm['success_rate']:>11.0%}")
print(f"{'Avg Steps (successful)':<32} {drl['avg_steps']:>12.1f} {sfm['avg_steps']:>12.1f}")
print(f"{'Min Steps (successful)':<32} {drl['min_steps']:>12.0f} {sfm['min_steps']:>12.0f}")
print(f"{'Max Steps (successful)':<32} {drl['max_steps']:>12.0f} {sfm['max_steps']:>12.0f}")
print(divider)
print(f"{'Avg Collisions / Episode':<32} {drl['avg_collisions']:>12.2f} {sfm['avg_collisions']:>12.2f}")
print(f"{'Avg Proxemics Viol. / Episode':<32} {drl['avg_proxemics']:>12.2f} {sfm['avg_proxemics']:>12.2f}")
print(divider)
print(f"{'Avg Reward / Episode':<32} {drl['avg_reward']:>12.1f} {sfm['avg_reward']:>12.1f}")
print("=" * 62)

# Verdict
print("\nVerdict:")
if drl["avg_collisions"] < sfm["avg_collisions"]:
  col_pct = (1 - drl["avg_collisions"] / sfm["avg_collisions"]) * 100
  print(f"  ✓ DRL reduces collisions by {col_pct:.0f}%")
else:
  print(f"  ✗ DRL has more collisions than SFM")

if drl["avg_proxemics"] < sfm["avg_proxemics"]:
  prox_pct = (1 - drl["avg_proxemics"] / sfm["avg_proxemics"]) * 100
  print(f"  ✓ DRL reduces proxemics violations by {prox_pct:.0f}%")
else:
  print(f"  ✗ DRL has more proxemics violations than SFM")

if drl["success_rate"] < sfm["success_rate"]:
  print(f"  △ DRL success rate lower ({drl['success_rate']:.0%} vs {sfm['success_rate']:.0%}) — trades reliability for safety")
else:
  print(f"  ✓ DRL matches or exceeds SFM success rate")

if drl["avg_steps"] > sfm["avg_steps"]:
  step_pct = (drl["avg_steps"] / sfm["avg_steps"] - 1) * 100
  print(f"  △ DRL takes {step_pct:.0f}% more steps — longer paths to avoid humans")
else:
  print(f"  ✓ DRL reaches goal faster than SFM")
