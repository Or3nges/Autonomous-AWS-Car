# deploy_model.py
# Uses a trained model to control a real robot car in real time

import torch
import numpy as np
import cv2
import time
from train_and_collect import Actor, Args
from imitation_gym_wrappers.remote_gym_wrapper import GymClient
from imitation_gym_wrappers.image_obs_wrapper import ImageObsWrapper

class RealTimeModelDriver:
    def __init__(self, model_path, env):
        self.env = env
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        self.args = Args()

        self.actor = Actor(obs_dim, act_dim).to(self.args.device)
        self.actor.load_state_dict(torch.load(model_path, map_location=self.args.device))
        self.actor.eval()

    def run(self, episodes=-1):
        print("🚗 Real-time model deployment started...")
        episode = 0
        obs, _ = self.env.reset()

        while True:
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.args.device).unsqueeze(0)
            with torch.no_grad():
                action, _, _ = self.actor.get_action(obs_tensor, deterministic=True)
            action = action.cpu().numpy()[0]

            obs, reward, terminated, truncated, _ = self.env.step(action)
            print(f"[EP {episode}] Action: {action} | Reward: {reward:.2f}")

            if terminated or truncated:
                episode += 1
                if episodes > 0 and episode >= episodes:
                    break
                obs, _ = self.env.reset()

            time.sleep(1.0 / 30.0)  # ~30 FPS timing loop

        print("✅ Deployment finished.")

if __name__ == "__main__":
    # Replace with your robot's IP
    robot_ip = "192.168.1.100"
    env = GymClient("deepracer-01.dis.lab", 7340, ip=robot_ip)
    env = ImageObsWrapper(env)

    driver = RealTimeModelDriver(model_path="finetuned_model.pth", env=env)
    driver.run(episodes=5)