import gymnasium as gym
import numpy as np
import torch
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper
from tqdm import tqdm

import bip_imitation.envs

### config
# env_string = "InternalStateCarRacing-v0"
# recording_string = "car_racing"

env_string = "MountainCar-v0"
recording_string = "mountain_car"

discrete = recording_string == "mountain_car"

epochs = 10_000
batch_size = 256
device = "cpu"


### setup
env = gym.make(env_string)

rec_env = gym.make(env_string)
recorder = RecorderWrapper(rec_env, 10000)
recorder.load_buffer(recording_string)
print(f"{recorder.pos} transitions in buffer")
rb = recorder.get_sb3_buffer(device=device)


### setup model
if discrete:
    model = torch.nn.Sequential(
        torch.nn.Linear(env.observation_space.shape[0], 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, env.action_space.n),
        torch.nn.Softmax(),
    ).to(device)
else:
    model = torch.nn.Sequential(
        torch.nn.Linear(env.observation_space.shape[0], 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, env.action_space.shape[0]),
    ).to(device)

optimizer = torch.optim.Adam(model.parameters())

### train agent

for _ in tqdm(range(epochs)):
    data = rb.sample(batch_size)

    if discrete:
        model_output = model(data.observations)
        loss = torch.gather(model_output, 1, data.actions)
        loss = -torch.log(loss)
        loss = loss.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    else:
        model_output = model(data.observations)
        loss = (model_output - data.actions) ** 2
        loss = loss.mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


### evaluate agent
env = gym.make(env_string, render_mode="human")
obs, info = env.reset()
total_reward = 0
while True:
    torch_obs = torch.tensor(obs, device=device)
    if discrete:
        action = torch.argmax(model(torch_obs))
    else:
        action = model(torch_obs)
    action = action.detach().cpu().numpy()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    if terminated or truncated:
        print(f"got {total_reward} return")
        total_reward = 0
        obs, info = env.reset()
