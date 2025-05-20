import pickle

import gymnasium as gym
import numpy as np
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper

import bip_imitation.envs
from bip_imitation.iqlearn import IQLearn

device = "cpu"


def regularizer(x):
    return x**2 / 40


env = gym.wrappers.TransformReward(gym.make("MountainCarContinuous-v0"), lambda _: -1)

agent_name = "mountain_car_continuous_imitation_10000.agent"
with open(f"{agent_name}", "rb") as f:
    iqlearn = pickle.load(f)
iqlearn.args.device = device
iqlearn.actor.to(device)
iqlearn.qf1.to(device)
iqlearn.qf2.to(device)

## evaluate iqlearn
avg_env = gym.make("MountainCarContinuous-v0")
steps = np.zeros((20,), dtype=np.uint32)
for i in range(20):
    obs, info = avg_env.reset()
    terminated = False
    truncated = False
    step = 0
    while not (terminated or truncated):
        action, _states = iqlearn.predict(obs, deterministic=True)
        obs, rewards, terminated, truncated, info = avg_env.step(action)
        step += 1
    steps[i] = step
print(f"{steps.mean()} steps taken on average")
avg_env.close()

sac = IQLearn(
    env,
    sac_args={
        "use_targets": False,
        "buffer_size": 10000,
        "autotune": False,
        "device": device,
    },
)
sac.set_bias_actor(iqlearn.actor)
sac.actor.load_state_dict(iqlearn.actor.state_dict())

sac.alpha = 0.4
sac.sac_learn(5000)
sac.alpha = 0.2
sac.sac_learn(5000)
sac.alpha = 0.1
sac.sac_learn(5000)

## evaluate policy
avg_env = gym.make("MountainCarContinuous-v0")
steps = np.zeros((20,), dtype=np.uint32)
for i in range(20):
    obs, info = avg_env.reset()
    terminated = False
    truncated = False
    step = 0
    while not (terminated or truncated):
        action, _states = sac.predict(obs, deterministic=True)
        obs, rewards, terminated, truncated, info = avg_env.step(action)
        step += 1
    steps[i] = step
print(f"{steps.mean()} steps taken on average")
avg_env.close()

## display policy
display_env = gym.make("MountainCarContinuous-v0", render_mode="human")
steps = np.zeros((20,), dtype=np.uint32)
for i in range(20):
    obs, info = display_env.reset()
    terminated = False
    truncated = False
    step = 0
    while not (terminated or truncated):
        action, _states = sac.predict(obs, deterministic=True)
        obs, rewards, terminated, truncated, info = display_env.step(action)
        step += 1
    steps[i] = step
print(f"{steps.mean()} steps taken on average")
display_env.close()
