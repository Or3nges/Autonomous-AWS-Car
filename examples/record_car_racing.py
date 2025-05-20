import gymnasium as gym
from imitation_gym_wrappers.manual_control import ManualControl
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper

import bip_imitation.envs

env = gym.make("InternalStateCarRacing-v0", render_mode="rgb_array")
env = RecorderWrapper(env, 10000)
config = {
    "max_fps": 30,
    "default_action": [0, 0],
    "display_size": (800, 600),
    "wait_for_input": False,
    "keymap": {
        "a": [{"dim": 0, "value": -0.5}],
        "s": [{"dim": 1, "value": -0.5}],
        "d": [{"dim": 0, "value": 0.5}],
        "w": [{"dim": 1, "value": 0.5}],
    },
    "joystick": {
        "axis": [
            {
                "index": 5,
                "type": "linear_transform",
                "dim": 1,
                "args": {"low": 0, "high": 0.5},
            },
            {
                "index": 2,
                "type": "linear_transform",
                "dim": 1,
                "args": {"low": 0, "high": -0.5},
            },
            {
                "index": 0,
                "type": "polynomial_transform",
                "dim": 0,
                "args": {"low": -1, "high": 1, "exponent": 3},
            },
        ],
        "keys": [
            {"index": 0, "actions": [{"dim": 1, "value": 0.5}]},
            {"index": 2, "actions": [{"dim": 1, "value": -0.5}]},
        ],
    },
}


mc = ManualControl(env, config)
pos = 0
for _ in range(5):
    mc.run(1)
    if input("keep? [y/N]") == "y":
        pos = env.pos
    else:
        env.pos = pos

env.save_buffer("car_racing")
