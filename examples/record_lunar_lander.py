import gymnasium as gym
from imitation_gym_wrappers.manual_control import ManualControl
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper

env = gym.make("LunarLander-v2", render_mode="rgb_array")
record_env = RecorderWrapper(env, 10000)

config = {
    "max_fps": 60,
    "default_action": 0,
    "wait_for_input": False,
    "display_size": (800, 600),
    "keymap": {"a": 1, "w": 2, "d": 3, "left": 0, "right": 2},
    "joystick": {
        "axis": [
            {
                "index": 0,
                "type": "higher_than",
                "args": {"threshold": 0.7, "action": 2},
            },
            {
                "index": 0,
                "type": "lower_than",
                "args": {"threshold": -0.7, "action": 0},
            },
        ],
        "keys": [{"index": 4, "action": 0}, {"index": 5, "action": 2}],
    },
}
mc = ManualControl(record_env, config)
mc.run(10)

record_env.save_buffer("lunar_lander")
