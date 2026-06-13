from simulation import SAMNenv
import numpy as np

def sfm_action(obs, num_humans=3, desired_speed=1.2, tau=0.5, A=2.0, B=0.3, agent_radius=0.3, human_radius=0.3):
  velocity = obs[2:4]
  goal_rel = obs[4:6]
  goal_dist = obs[6]

  if goal_dist < 0.1:
    f_goal = np.zeros(2)
  else:
    e_goal = goal_rel / goal_dist
    desired_velocity = desired_speed * e_goal
    f_goal = (desired_velocity - velocity) / tau

  f_rep = np.zeros(2)
  for i in range(num_humans):
    human_rel = obs[7 + 2*i : 9 + 2*i]   
    diff = -human_rel                       
    dist = np.linalg.norm(diff)
    if dist < 1e-6:
      continue
    e_ij = diff / dist
    overlap = agent_radius + human_radius - dist
    f_rep += A * np.exp(overlap / B) * e_ij

  total_force = f_goal + f_rep
  action = np.clip(total_force / 3.0, -1.0, 1.0)
  return action


if __name__ == "__main__":
  env = SAMNenv(num_humans=3)
  max_steps = env.max_steps
  results = []

  N_EPISODES = 50
  for ep in range(N_EPISODES):
    obs, info = env.reset()

    steps = 0
    total_reward = 0.0
    collisions = 0
    proxemics_violations = 0
    success = False

    for i in range(max_steps):
      action = sfm_action(obs)
      obs, reward, done, truncated, info = env.step(action)
      total_reward += reward
      steps += 1
      if info["collision"]: collisions += 1
      if info["proxemics_violation"]: proxemics_violations += 1
      if info["goal_reached"]: success = True
      if done or truncated: break

    result = {
      "success": success,
      "steps": steps,
      "total_reward": total_reward,
      "collisions": collisions,
      "proxemics_violations": proxemics_violations
    }
    results.append(result)

  success_rate = np.mean([r["success"] for r in results])
  avg_steps_to_goal = np.mean([r["steps"] for r in results if r["success"]]) if any(r["success"] for r in results) else float("nan")
  avg_collisions = np.mean([r["collisions"] for r in results])
  avg_proxemics_violations = np.mean([r["proxemics_violations"] for r in results])

  print("SFM Baseline Results:")
  print(f"Success rate: {success_rate:.2%}")
  print(f"Avg steps to goal (successful episodes): {avg_steps_to_goal:.1f}")
  print(f"Avg collisions per episode: {avg_collisions:.2f}")
  print(f"Avg proxemics violations per episode: {avg_proxemics_violations:.2f}")
