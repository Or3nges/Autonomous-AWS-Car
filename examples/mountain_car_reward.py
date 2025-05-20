import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

gamma = 0.99


class RewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.last_obs = None

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.last_obs = obs
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)

        last_pos = self.last_obs[0]  # type: ignore
        last_vel = self.last_obs[1]  # type: ignore
        pos = obs[0]
        vel = obs[1]

        # change reward here
        reward = 0

        self.last_obs = obs
        return obs, reward, terminated, truncated, info


# train PPO
env = RewardWrapper(gym.make("MountainCar-v0"))
model = PPO("MlpPolicy", env, gamma=gamma)
model.learn(200_000, progress_bar=True)

# calculate average
avg_env = gym.make("MountainCar-v0")
steps = np.zeros((10,), dtype=np.uint32)
for i in range(10):
    obs, info = avg_env.reset()
    terminated = False
    truncated = False
    step = 0
    while not (terminated or truncated):
        action, _states = model.predict(obs, deterministic=True)
        obs, rewards, terminated, truncated, info = avg_env.step(action)
        step += 1
    steps[i] = step
print(f"{steps.mean()} steps taken on average")

# render
render_env = gym.make("MountainCar-v0", render_mode="human")
obs, info = render_env.reset()
terminated = False
truncated = False
i = 0
while not (terminated or truncated):
    action, _states = model.predict(obs, deterministic=True)
    obs, rewards, terminated, truncated, info = render_env.step(action)
    i += 1
print(f"{i} steps taken")
render_env.close()
