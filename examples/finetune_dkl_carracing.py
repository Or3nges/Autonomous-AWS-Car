import pickle

import gymnasium as gym
import numpy as np
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper

import bip_imitation.envs
from bip_imitation.iqlearn import IQLearn

device = "cpu"


def regularizer(x):
    return x**2 / 40


class ShapingWrapperCarracing(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        obs, env_reward, terminated, truncated, info = super().step(action)

        offset = obs[0]
        angle_to_road = obs[1]
        angle_to_2m = obs[2]
        angle_to_5m = obs[3]
        angle_to_10m = obs[4]
        angular_velocity = obs[5]
        velocity = obs[6]

        # set reward here
        middle_of_lane_reward = 1 - np.abs(offset) / 10
        velocity_reward = 1 - (np.abs(velocity - 50) / 50)
        a = 10
        b = 0
        reward = a * middle_of_lane_reward + b * velocity_reward

        # reset to original reward, if you want to do shaping comment out this line
        reward = env_reward

        return obs, reward, terminated, truncated, info


env = ShapingWrapperCarracing(gym.make("InternalStateCarRacing-v0"))

agent_name = "car_racing_imitation_10000.agent"
with open(f"{agent_name}", "rb") as f:
    iqlearn = pickle.load(f)
iqlearn.args.device = device
iqlearn.actor.to(device)
iqlearn.qf1.to(device)
iqlearn.qf2.to(device)

## evaluate iqlearn
avg_env = ShapingWrapperCarracing(gym.make("InternalStateCarRacing-v0"))
rewards = np.zeros((20,), dtype=np.float32)
for i in range(20):
    obs, info = avg_env.reset()
    terminated = False
    truncated = False
    step = 0
    total_reward = 0
    while not (terminated or truncated):
        action, _states = iqlearn.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = avg_env.step(action)
        total_reward += reward
        step += 1
    rewards[i] = total_reward
print(f"{rewards.mean()} mean reward")
avg_env.close()

sac = IQLearn(
    env,
    sac_args={
        "use_targets": True,
        "buffer_size": 10000,
        "tau": 0.0005,
        "autotune": False,
        "device": device,
    },
)
sac.set_bias_actor(iqlearn.actor)
sac.actor.load_state_dict(iqlearn.actor.state_dict())

sac.alpha = 1.0
sac.sac_learn(5000)

## evaluate policy
avg_env = ShapingWrapperCarracing(gym.make("InternalStateCarRacing-v0"))
rewards = np.zeros((20,), dtype=np.float32)
for i in range(20):
    obs, info = avg_env.reset()
    terminated = False
    truncated = False
    step = 0
    total_reward = 0
    while not (terminated or truncated):
        action, _states = sac.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = avg_env.step(action)
        total_reward += reward
        step += 1
    rewards[i] = total_reward
print(f"{rewards.mean()} mean reward")
avg_env.close()

## display policy
display_env = gym.make("InternalStateCarRacing-v0", render_mode="human")
for i in range(20):
    obs, info = display_env.reset()
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action, _states = sac.predict(obs, deterministic=True)
        obs, rewards, terminated, truncated, info = display_env.step(action)
display_env.close()
