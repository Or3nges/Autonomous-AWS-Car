import time

import cv2
import gymnasium as gym
import numpy as np
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper


class SpoofEnv(gym.Env):
    def __init__(
        self,
    ):
        self.width = 80
        self.height = 37
        self.low_throttle = 0
        self.high_throttle = 1
        self.throttle_history_length = 5
        self.steer_history_length = 5
        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(0, 255, (self.height, self.width, 3), np.uint8),
                "last_actions": gym.spaces.Box(
                    np.array(
                        [self.low_throttle] * self.throttle_history_length
                        + [-1] * self.steer_history_length
                    ),
                    np.array(
                        [self.high_throttle] * self.throttle_history_length
                        + [+1] * self.steer_history_length
                    ),
                ),
                "delta_time": gym.spaces.Box(0, 1, (1,)),
            }
        )
        self.action_space = gym.spaces.Box(
            low=np.array([0, -1]), high=np.array([1, +1])
        )

    def reset(self, **kwargs):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0, False, False, {}


np_load = np.load
np.load = lambda *a, **k: np_load(
    *a, allow_pickle=True, **k
)  # for some reason loading this buffer needs allow_pickle=True...

env = SpoofEnv()
recorder = RecorderWrapper(env, 10000)
recorder.load_buffer("deepracer")

for img in recorder.observations["image"][: recorder.pos, :, :, 2:]:  # type: ignore
    cv2.imshow("image", cv2.resize(img, (800, 370)))
    cv2.waitKey(1)
    time.sleep(0.05)
