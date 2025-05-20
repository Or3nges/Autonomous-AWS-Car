import pickle

import gymnasium as gym
import numpy as np
import torch
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper

import bip_imitation.envs
from bip_imitation.iqlearn import IQLearn

# env_string = "InternalStateCarRacing-v0"
# recording_string = "car_racing"

env_string = "MountainCarContinuous-v0"
recording_string = "mountain_car_continuous"

device = "cpu"

env = gym.make(env_string)

rec_env = gym.make(env_string)
recorder = RecorderWrapper(rec_env, 10000)
recorder.load_buffer(recording_string)
print(f"{recorder.pos} transitions in buffer")


def regularizer(x):
    return x**2 / 10


iqlearn = IQLearn(
    env,
    regularizer=regularizer,
    sac_args={"device": device},
)
iqlearn.set_demonstration_buffer(recorder.get_sb3_buffer(device=device))
iqlearn.learn(10_000)

agent_name = f"{recording_string}_imitation"
save_name = f"{agent_name}_{iqlearn.n_updates}.agent"
with open(save_name, "wb") as f:
    pickle.dump(iqlearn, f)
print(f"saved agent as {save_name}")

env = gym.make(env_string, render_mode="human")
obs, info = env.reset()
while True:
    action, _ = iqlearn.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
