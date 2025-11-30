import json

import gymnasium as gym
from imitation_gym_wrappers.manual_control import ManualControl
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper
from imitation_gym_wrappers.remote_gym_wrapper import GymClient

num = 5
record_env = GymClient(f"deepracer-0{num}.dis.lab", 7340, ip="10.203.14.134")
record_env = RecorderWrapper(record_env, 10000)
config = json.load(open("deepracerconfig.json", "r"))
mc = ManualControl(record_env, config)
mc.run(10)

record_env.save_buffer("deepracer")
print(record_env.load_buffer("deepracer"))
