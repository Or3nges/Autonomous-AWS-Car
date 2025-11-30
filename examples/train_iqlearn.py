import pickle
import gymnasium as gym
import numpy as np
import torch
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper

import bip_imitation.envs
from bip_imitation.iqlearn import IQLearn

env_string = "InternalStateCarRacing-v0"
recording_string = "deepracer"

device = "cpu"

env = gym.make(env_string)

rec_env = gym.make(env_string)
recorder = RecorderWrapper(rec_env, 10000)

# Enable pickle loading for NumPy arrays
np_load = np.load
np.load = lambda *a, **k: np_load(*a, allow_pickle=True, **k)

# Load buffer
recorder.load_buffer(recording_string)
print(f"{recorder.pos} transitions in buffer")

# Initialize IQLearn before accessing buffer
iqlearn = IQLearn(env, sac_args={"device": device})

# Fix observation structure
if hasattr(recorder.observations, "item"):
    # Get the actual dictionary from the 0-dimensional array
    obs_dict = recorder.observations.item()
    
    # Create a properly structured dictionary of arrays
    fixed_observations = {}
    for key in recorder.observation_space:
        if key in obs_dict:
            # Each key should have an array of observations
            fixed_observations[key] = np.array([obs_dict[key][i] for i in range(recorder.pos)])
    
    # Replace the original observations with fixed structure
    recorder.observations = fixed_observations

# Now get the buffer safely
buffer = recorder.get_sb3_buffer(device=device)
iqlearn.set_demonstration_buffer(buffer)
iqlearn.learn(10_000)

agent_name = f"{recording_string}_imitation"
save_name = f"{agent_name}_{iqlearn.n_updates}.agent"
with open(save_name, "wb") as f:
    pickle.dump(iqlearn, f)
print(f"saved agent as {save_name}")

# Visualization code remains unchanged
env = gym.make(env_string, render_mode="human")
obs, info = env.reset()
while True:
    action, _ = iqlearn.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()
