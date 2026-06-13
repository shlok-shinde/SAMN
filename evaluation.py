from simulation import SAMNenv
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

eval_env = DummyVecEnv([lambda: SAMNenv(num_humans=3)])
eval_env = VecNormalize.load("samn_vecnormalize.pkl", eval_env)

eval_env.training = False
eval_env.norm_reward = False

model = PPO.load("samn_ppo.zip", env=eval_env)
max_steps = eval_env.get_attr("max_steps")[0]
results = []

N_EPISODES = 50
for _ in range(N_EPISODES):
  obs = eval_env.reset()

  steps = 0
  total_reward = 0.0
  collisions = 0
  proxemics_violations = 0
  success = False

  for i in range(max_steps):
    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, done, info = eval_env.step(action)
    total_reward += rewards[0]
    steps += 1
    if info[0]["collision"]: collisions += 1
    if info[0]["proxemics_violation"]: proxemics_violations += 1
    if info[0]["goal_reached"]: success = True
    if done[0]: break

  result = {
    "success": success,
    "steps": steps,
    "total_reward": total_reward,
    "collisions": collisions,
    "proxemics_violations": proxemics_violations
  }
  results.append(result)

success_rate = np.mean([r["success"] for r in results])
avg_steps_to_goal = np.mean([r["steps"] for r in results if r["success"]])
avg_collisions = np.mean([r["collisions"] for r in results])
avg_proxemics_violations = np.mean([r["proxemics_violations"] for r in results])

print(f"Success rate: {success_rate:.2%}")
print(f"Avg steps to goal (successful episodes): {avg_steps_to_goal:.1f}")
print(f"Avg collisions per episode: {avg_collisions:.2f}")
print(f"Avg proxemics violations per episode: {avg_proxemics_violations:.2f}")