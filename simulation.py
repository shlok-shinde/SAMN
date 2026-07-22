import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3.common.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

class Agent:
  def __init__(self, x, y, goal_x, goal_y, max_speed=1.5):
    self.position = np.array([x, y], dtype=float)
    self.velocity = np.array([0.0, 0.0], dtype=float)
    self.goal = np.array([goal_x, goal_y], dtype=float)
    self.radius = 0.3
    self.max_speed = max_speed

  def compute_goal_force(self, desired_speed=1.2, tau=0.5):
    direction = self.goal - self.position
    dist = np.linalg.norm(direction)
    if dist < 0.1:
      return np.zeros(2)
    e_goal = direction / dist
    desired_velocity = desired_speed * e_goal
    return (desired_velocity - self.velocity) / tau

  def compute_repulsion(self, other_position, other_radius, A=2.0, B=0.3):
    diff = self.position - other_position
    dist = np.linalg.norm(diff)
    if dist < 1e-6:
      return np.zeros(2)
    e_ij = diff / dist
    overlap = self.radius + other_radius - dist
    return A * np.exp(overlap / B) * e_ij

  def update(self, total_force, dt=0.05):
    """Apply force, clamp speed, integrate position."""
    self.velocity += total_force * dt
    speed = np.linalg.norm(self.velocity)
    if speed > self.max_speed:
      self.velocity = (self.velocity / speed) * self.max_speed
    self.position += self.velocity * dt

  @property
  def goal_reached(self):
    return bool(np.linalg.norm(self.goal - self.position) < 0.3)

class Human:
  def __init__(self, x, y, goal_x, goal_y, max_speed=1.0):
    self.position = np.array([x, y], dtype=float)
    self.velocity = np.array([0.0, 0.0], dtype=float)
    self.goal = np.array([goal_x, goal_y], dtype=float)
    self.radius = 0.3
    self.max_speed = max_speed

  def compute_goal_force(self, desired_speed=0.8, tau=0.5):
    direction = self.goal - self.position
    dist = np.linalg.norm(direction)
    if dist < 0.3:
      return np.zeros(2)
    e_goal = direction / dist
    desired_velocity = desired_speed * e_goal
    return (desired_velocity - self.velocity) / tau

  def compute_repulsion(self, other_position, other_radius, A=2.0, B=0.3):
    diff = self.position - other_position
    dist = np.linalg.norm(diff)
    if dist < 1e-6:
      return np.zeros(2)
    e_ij = diff / dist
    overlap = self.radius + other_radius - dist
    return A * np.exp(overlap / B) * e_ij

  @property
  def goal_reached(self):
    return bool(np.linalg.norm(self.goal - self.position) < 0.3)

  def update(self, total_force, dt=0.05):
    self.velocity += total_force * dt
    speed = np.linalg.norm(self.velocity)
    if speed > self.max_speed:
      self.velocity = (self.velocity / speed) * self.max_speed
    self.position += self.velocity * dt

class SAMNenv(gym.Env):
  def __init__(self, num_humans=3, width=12, height=6, max_steps=500):
    super().__init__()
    self.width = width
    self.height = height
    self.num_humans = num_humans
    self.max_steps = max_steps

    self.observation_space = spaces.Box(
      low=-np.inf, high=np.inf,
      shape=(7 + 2 * num_humans,), dtype=np.float32
    )
    # Action = desired velocity offset (force-like), NOT raw velocity
    self.action_space = spaces.Box(
      low=-1.0, high=1.0, shape=(2,), dtype=np.float32
    )

    self.agent = None
    self.humans = []

  def reset(self, seed=None, options=None):
    super().reset(seed=seed)

    self.agent = None
    self.humans = []

    self.agent = Agent(0.0, 0.0, 10.0, 0.0)
    for i in range(self.num_humans):
      px = np.random.uniform(2, 8)
      py = np.random.uniform(-2, 2)
      gx = np.random.uniform(1, self.width - 1)
      gy = np.random.uniform(-self.height / 2 + 0.5, self.height / 2 - 0.5)
      self.humans.append(Human(px, py, gx, gy))

    self.prev_dist = np.linalg.norm(self.agent.goal - self.agent.position)
    self.current_step = 0
    return self._get_obs(), {}

  def step(self, action):
    self.current_step += 1
    
    force = action.astype(float) * 3.0 
    self.agent.update(force, dt=0.05)
    self.agent.position[0] = np.clip(self.agent.position[0], 0.0, self.width)
    self.agent.position[1] = np.clip(self.agent.position[1], -self.height / 2, self.height / 2)

    for h in self.humans:
      force = h.compute_goal_force()
      for other_h in self.humans:
        if other_h is h:
          continue
        force += h.compute_repulsion(other_h.position, other_h.radius)
      force += h.compute_repulsion(self.agent.position, self.agent.radius)
      h.update(force)

    for h in self.humans:
      h.position[0] = np.clip(h.position[0], 0.0, self.width)
      h.position[1] = np.clip(h.position[1], -self.height / 2, self.height / 2)
      if h.goal_reached:
        h.goal = np.array([
          np.random.uniform(1, self.width - 1),
          np.random.uniform(-self.height / 2 + 0.5, self.height / 2 - 0.5)
        ])

    reward = self._compute_reward()
    done = self.agent.goal_reached
    truncated = self.current_step >= self.max_steps

    # Add timeout penalty when truncated (never reached goal)
    if truncated and not done:
      reward -= 10.0

    self.prev_dist = np.linalg.norm(self.agent.goal - self.agent.position)

    obs = self._get_obs()
    info = {
      "collision": False,
      "proxemics_violation": False,
      "goal_reached": done
    }

    for h in self.humans:
      dist = np.linalg.norm(h.position - self.agent.position)
      combined_radius = self.agent.radius + h.radius
      if dist < combined_radius:
        info["collision"] = True
      elif dist < 0.75:
        info["proxemics_violation"] = True
        
    return obs, float(reward), done, truncated, info

  def _get_obs(self):
    # Sort humans by distance to agent, take nearest num_humans
    dists = [np.linalg.norm(h.position - self.agent.position) for h in self.humans]
    sorted_humans = [self.humans[i] for i in np.argsort(dists)][:self.num_humans]

    goal_rel = self.agent.goal - self.agent.position

    obs = [
      self.agent.position[0],
      self.agent.position[1],
      self.agent.velocity[0],
      self.agent.velocity[1],
      goal_rel[0],
      goal_rel[1],
      np.linalg.norm(goal_rel),
    ]
    for h in sorted_humans:
      rel = h.position - self.agent.position
      obs += [rel[0], rel[1]]

    return np.array(obs, dtype=np.float32)

  def _compute_reward(self):
    # ---- Goal reached: big bonus ----
    if self.agent.goal_reached:
      return np.float32(200.0)

    reward = 0.0

    curr_dist = np.linalg.norm(self.agent.goal - self.agent.position)
    progress = self.prev_dist - curr_dist
    reward += 7.5 * progress

    reward -= 0.05

    for h in self.humans:
      dist = np.linalg.norm(h.position - self.agent.position)
      combined_radius = self.agent.radius + h.radius
      if dist < combined_radius:
        reward -= 10.0

      # Proximity discomfort (social zone: 0.6 to 0.75)
      elif dist < 0.75:
        reward -= 0.75 * (0.75 - dist)

    return np.float32(reward)


if __name__ == "__main__":
  print("Running env checker...")
  test_env = SAMNenv(num_humans=3)
  check_env(test_env, warn=True)
  print("Environment check passed!\n")

  vec_env = DummyVecEnv([lambda: Monitor(SAMNenv(num_humans=3))])
  vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_reward=10.0)

  model = PPO(
    "MlpPolicy",
    vec_env,
    verbose=1,
    tensorboard_log="./tb_logs/",
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.995,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.005,
    vf_coef=0.5,
    max_grad_norm=0.5,
    policy_kwargs=dict(net_arch=[dict(pi=[128, 128], vf=[128, 128])]),
  )

  eval_env = DummyVecEnv([lambda: Monitor(SAMNenv(num_humans=3))])
  eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_reward=10.0)

  callback = EvalCallback(
    eval_env,
    best_model_save_path='./best_model/',
    eval_freq=4096,
    n_eval_episodes=10,
    deterministic=True,
    verbose=1,
  )

  model.learn(total_timesteps=500_000, callback=callback)
  model.save("samn_ppo")
  vec_env.save("samn_vecnormalize.pkl")
  print("Training complete!")