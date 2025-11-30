# auto_pilot_control.py
import json
from imitation_gym_wrappers.manual_control import ManualControl
from imitation_gym_wrappers.remote_gym_wrapper import GymClient
from imitation_gym_wrappers.recorder_wrapper import RecorderWrapper
from real_time_logger import RealTimeLogger
import cv2
import numpy as np
from copy import deepcopy

class PIDController:
    def __init__(self, kp, ki, kd):
        self.kp, self.ki, self.kd = kp, ki, kd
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
    if not contours: return 0
    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M["m00"] == 0: return 0
    cx = int(M["m10"] / M["m00"])
    return cx - (image.shape[1] // 2)

class AutoPilotManualControl(ManualControl):
    def __init__(self, env, config):
        super().__init__(env, config)
        self.pid = PIDController(kp=0.1, ki=0.0, kd=0.05)
        self.throttle = config.get("default_action", [0.45, 0.0, 0.0])[0]
        self.logger = RealTimeLogger(config.get("log_dir", "robot_logs"))

    def override_action(self, obs, img_for_cv=None):
        img = img_for_cv if img_for_cv is not None else obs["image"][:, :, 2:]
        if img.shape[2] > 3: img = img[:, :, :3]
        resized = cv2.resize(img, (160, 74))
        offset = detect_lane_offset(resized)
        steering = float(self.pid.compute(offset, dt=0.05))
        key_states = {"w": True}
        if steering > 0.05: key_states["d"] = True
        elif steering < -0.05: key_states["a"] = True
        axis_map = {"w": 0, "a": 1, "d": 1}
        mapped = {axis_map[k]: v for k, v in key_states.items() if k in axis_map}
        return self._get_action_from_keymap(mapped, deepcopy(self.config["default_action"]))

    def run(self, episodes=-1):
        import pygame
        pygame.init()
        display = pygame.display.set_mode(self.config["display_size"])
        clock = pygame.time.Clock()
        obs, _ = self.env.reset()
        step = 0

        while True:
            raw = obs["image"]
            img = raw[:, :, 2:] if raw.shape[2] > 3 else raw
            img_disp = img.transpose((1, 0, 2))
            surface = pygame.surfarray.make_surface(img_disp)
            surface = pygame.transform.scale(surface, self.config["display_size"])
            display.blit(surface, (0, 0))
            pygame.display.update()

            action = self.override_action(obs, img)
            self.logger.log(img, action)
            obs, _, term, trunc, _ = self.env.step(action)
            if term or trunc: obs, _ = self.env.reset()
            if cv2.waitKey(1) == 27: break
            clock.tick(self.config["max_fps"])
        self.logger.close()
        pygame.quit()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    config = json.load(open("deepracerconfig.json"))
    ip = "10.203.14.248"  # Your robot's IP
    env = GymClient("deepracer-05.dis.lab", 7340, ip=ip)
    env = RecorderWrapper(env, 10000)
    mc = AutoPilotManualControl(env, config)
    mc.run()
