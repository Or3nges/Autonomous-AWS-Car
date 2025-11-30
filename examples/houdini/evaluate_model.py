# evaluate_model.py
# Runs a trained model in the environment with no learning to evaluate imitation performance

import torch
import numpy as np
from train_and_collect import Actor, Args
import gymnasium as gym
import cv2
from tqdm import tqdm


def evaluate(env_fn, model_path="real_car_model.pth", episodes=5, record=False):
    env = env_fn()
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    args = Args()
    actor = Actor(obs_dim, act_dim).to(args.device)
    actor.load_state_dict(torch.load(model_path, map_location=args.device))
    actor.eval()

    print(f"✅ Loaded model from {model_path}. Starting evaluation...")

    for ep in range(episodes):
        obs, _ = env.reset()
        total_reward = 0
        frames = []
        done = False

        while not done:
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=args.device).unsqueeze(0)
            with torch.no_grad():
                action, _, _ = actor.get_action(obs_tensor, deterministic=True)
            action = action.cpu().numpy()[0]
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated

            if record:
                frame = env.render()
                frames.append(frame)

        print(f"🎯 Episode {ep+1} reward: {total_reward:.2f}")

        if record:
            out_name = f"eval_ep{ep+1}.avi"
            h, w, _ = frames[0].shape
            writer = cv2.VideoWriter(out_name, cv2.VideoWriter_fourcc(*"XVID"), 30, (w, h))
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            print(f"🎥 Saved episode video to {out_name}")

if __name__ == "__main__":
    def dummy_env():
        from imitation_gym_wrappers.image_obs_wrapper import ImageObsWrapper
        env = gym.make("CarRacing-v2", render_mode="rgb_array")
        return ImageObsWrapper(env)

    evaluate(dummy_env, model_path="real_car_model.pth", episodes=3, record=True)
