import gymnasium as gym
from imitation_gym_wrappers.manual_control import ManualControl
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper

record_env = gym.make("MountainCarContinuous-v0", render_mode="rgb_array")
record_env = RecorderWrapper(record_env, 10000)
config = {
    "max_fps": 60,
    "default_action": [0.0],
    "wait_for_input": False,
    "display_size": (800, 600),
    "reset_input": ["a", "d"],
    "keymap": {
        "a": [{"dim": 0, "value": -1}],
        "d": [{"dim": 0, "value": 1}],
    },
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

record_env.save_buffer("mountain_car_continuous")
