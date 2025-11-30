# fine_tune_rl.py
# Fine-tunes a pretrained SAC agent on the robot or simulator using real-time rollouts

import os
import ast
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from dataclasses import dataclass

import gymnasium as gym
from stable_baselines3.common.buffers import ReplayBuffer

from train_and_collect import Actor, SoftQNetwork, IQLearn, Args

@dataclass
class FineTuneArgs:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    buffer_size: int = 50000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    learning_starts: int = 1000
    policy_lr: float = 3e-4
    q_lr: float = 3e-4
    policy_frequency: int = 1
    train_steps: int = 20000


def fine_tune(env_fn, model_path="real_car_model.pth"):
    # Prepare environment
    env = env_fn()
    obs_shape = env.observation_space.shape[0]
    act_shape = env.action_space.shape[0]
    args = FineTuneArgs()
    agent = IQLearn(obs_shape, act_shape, args)

    # Load pretrained actor
    agent.actor.load_state_dict(torch.load(model_path))
    print("✅ Loaded model from", model_path)

    # Fine-tune in the environment
    obs, _ = env.reset()
    for step in tqdm(range(args.train_steps)):
        action = agent.actor.get_action(torch.tensor(obs, dtype=torch.float32, device=args.device).unsqueeze(0))[0]
        action_np = action.detach().cpu().numpy()[0]
        next_obs, reward, done, truncated, _ = env.step(action_np)

        agent.rb.add(obs, next_obs, action_np, reward, done or truncated, {})
        obs = next_obs if not (done or truncated) else env.reset()[0]

        if step >= args.learning_starts:
            batch = agent.rb.sample(args.batch_size)
            agent.update_critic(batch)
            if step % args.policy_frequency == 0:
                agent.update_actor(batch)

    agent.save("finetuned_model.pth")
    print("✅ Saved fine-tuned model to finetuned_model.pth")


if __name__ == "__main__":
    # Example for using a spoof or simulator. Replace with your robot GymClient wrapped in obs wrapper
    def dummy_env():
        from imitation_gym_wrappers.image_obs_wrapper import ImageObsWrapper
        import gymnasium as gym
        env = gym.make("CarRacing-v2", render_mode="rgb_array")
        return ImageObsWrapper(env)

    fine_tune(dummy_env, model_path="real_car_model.pth")
