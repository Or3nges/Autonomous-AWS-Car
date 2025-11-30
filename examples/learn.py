import numpy as np
import time
import json
import cv2
import gymnasium as gym
from copy import deepcopy
from imitation_gym_wrappers.manual_control import ManualControl
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper
from imitation_gym_wrappers.remote_gym_wrapper import GymClient

class PIDController:
    def __init__(self, kp, ki, kd):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0
        self.integral = 0

    def compute(self, error, dt):
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt if dt > 0 else 0
        self.prev_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative


def detect_lane_offset(image):
    roi = image[image.shape[0] // 2 :, :, 0]
    _, binary = cv2.threshold(roi, 200, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M["m00"] == 0:
        return 0
    cx = int(M["m10"] / M["m00"])
    offset = cx - (image.shape[1] // 2)
    return offset


class AutoPilotManualControl(ManualControl):
    def __init__(self, env, config, throttle=0):
        super().__init__(env, config)
        self.pid = PIDController(kp=0.2, ki=0.0, kd=0.1)
        self.throttle = throttle
        self.autopilot = True

    def override_action(self, obs, img_for_cv=None):
        if img_for_cv is not None:
            img = img_for_cv
        else:
            img = obs["image"][:, :, 2:]

            if img.shape[2] == 1:
                img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
            elif img.shape[2] > 3:
                img = img[:, :, :3]

        resized = cv2.resize(img, (160, 74))
        offset = detect_lane_offset(resized)
        steering = float(self.pid.compute(offset, dt=0.05))

        key_states = {}
        
        key_states["w"] = True
        
        if abs(steering) < 0.01:
            pass
        elif steering > 0:
            key_states["d"] = True
        else:
            key_states["a"] = True

        axis_mapping = {"w": 0, "a": 1, "d": 1}
        mapped_key_states = {axis_mapping[key]: value for key, value in key_states.items() if key in axis_mapping}
        
        action = self._get_action_from_keymap(mapped_key_states, deepcopy(self.config["default_action"]))
        
        action[0] = self.throttle
        
        print(f"Offset={offset} -> Steering={steering:.2f} -> Action={action}")
        return action

    def get_action(self, obs, img_for_cv=None):
        if self.autopilot:
            return self.override_action(obs, img_for_cv=img_for_cv)
        else:
            return super().get_action(obs)

    def run(self, episodes: int = -1):
        import pygame
        episode = 0
        obs, _ = self.env.reset()
        pygame.init()
        display_size = self.config["display_size"] if "display_size" in self.config else (320, 240)
        gameDisplay = pygame.display.set_mode(display_size)
        pygame.display.set_caption("Autopilot Live View")
        clock = pygame.time.Clock()
        while True:
            raw_img = obs["image"]

            if hasattr(self.env, 'observations') and hasattr(self.env, 'pos'):
                if hasattr(self, '_first_run'):
                    pass
                else:
                    print(f"Observations type: {type(self.env.observations)}")
                    print(f"Image data type: {type(self.env.observations['image'])}")
                    print(f"Image data shape or len: {getattr(self.env.observations['image'], 'shape', len(self.env.observations['image']))}")
                    self._first_run = True
                
                current_idx = self.env.pos - 1 if self.env.pos > 0 else 0
                try:
                    img_data = self.env.observations["image"]
                    if isinstance(img_data, list):
                        img = img_data[current_idx]
                        if img.ndim >= 3 and img.shape[2] > 2:
                            img = img[:, :, 2:]
                    elif isinstance(img_data, np.ndarray):
                        if img_data.ndim == 4:
                            img = img_data[current_idx, :, :, 2:] if img_data.shape[3] > 2 else img_data[current_idx]
                        elif img_data.ndim == 3:
                            img = img_data[:, :, 2:] if img_data.shape[2] > 2 else img_data
                        else:
                            img = img_data
                    else:
                        raise ValueError(f"Unexpected data type: {type(img_data)}")
                    
                    print(f"Recorder image shape: {img.shape}, min/max: {img.min()}/{img.max()}")
                except (IndexError, ValueError, TypeError) as e:
                    print(f"Error accessing recorder image: {e}")
                    img = raw_img
                    if img.shape[2] > 2:
                        img = img[:, :, 2:]
            else:
                img = raw_img
                if img.shape[2] > 2:
                    img = raw_img[:, :, 2:]

            if len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[2] == 1:
                img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
            elif img.shape[2] > 3:
                img = img[:, :, :3]

            img_disp = img.transpose((1, 0, 2))

            surface = pygame.surfarray.make_surface(img_disp)
            surface = pygame.transform.scale(surface, display_size)
            gameDisplay.blit(surface, (0, 0))
            pygame.display.update()

            img_for_cv = img
            action = self.get_action(obs, img_for_cv=img_for_cv)
            obs, _, terminated, truncated, _ = self.env.step(action)

            vis = cv2.resize(img_for_cv.copy(), (800, 370))
            vis = cv2.putText(vis, f"Autopilot Active", (5, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Autopilot Live View", vis)
            if cv2.waitKey(1) == 27:
                pygame.quit()
                cv2.destroyAllWindows()
                return
            clock.tick(self.config["max_fps"] if "max_fps" in self.config else 30)
            if terminated or truncated:
                episode += 1
                if episodes > 0 and episode >= episodes:
                    break
                obs, _ = self.env.reset()
                print(f"episode {episode}")
        pygame.quit()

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


if __name__ == "__main__":
    import sys
    test_mode = False
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        test_mode = True

    config = json.load(open("deepracerconfig.json", "r"))

    if test_mode:
        np_load = np.load
        np.load = lambda *a, **k: np_load(
            *a, allow_pickle=True, **k
        )
        senv = SpoofEnv()
        env = RecorderWrapper(senv, 10000)
        env.load_buffer("deepracer_images_6-lap")
        print(f"Loaded buffer with {env.pos} frames, buffer type: {type(env.observations['image'])}", flush=True)
        mc = AutoPilotManualControl(env, config)
        mc.run(1)
    else:
        num = 4
        ip = "10.203.14.134"
        env = GymClient(f"deepracer-0{num}.dis.lab", 7340, ip=ip)
        env = RecorderWrapper(env, 10000)
        mc = AutoPilotManualControl(env, config)
        mc.run(10)
        env.save_buffer("deepracer")
