import os
import ast
import torch
import random
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import gymnasium as gym
from tqdm import tqdm
from dataclasses import dataclass
from stable_baselines3.common.buffers import ReplayBuffer

@dataclass
class Args:
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    buffer_size: int = 100000
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    learning_starts: int = 1000
    policy_lr: float = 3e-4
    q_lr: float = 3e-4
    policy_frequency: int = 1
    target_entropy: float = -1.0

class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        self.mean = nn.Linear(256, act_dim)
        self.log_std = nn.Linear(256, act_dim)

    def forward(self, obs):
        x = self.net(obs)
        mean = self.mean(x)
        log_std = torch.tanh(self.log_std(x))
        log_std = -5 + 0.5 * (2 + 5) * (log_std + 1)
        return mean, log_std

    def get_action(self, obs, deterministic=False):
        mean, log_std = self(obs)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = mean if deterministic else normal.rsample()
        y_t = torch.tanh(x_t)
        log_prob = normal.log_prob(x_t) - torch.log(1 - y_t.pow(2) + 1e-6)
        return y_t, log_prob.sum(1, keepdim=True), mean

class SoftQNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], dim=-1))

class IQLearn:
    def __init__(self, obs_dim, act_dim, args: Args):
        self.actor = Actor(obs_dim, act_dim).to(args.device)
        self.qf1 = SoftQNetwork(obs_dim, act_dim).to(args.device)
        self.qf2 = SoftQNetwork(obs_dim, act_dim).to(args.device)
        self.qf1_target = SoftQNetwork(obs_dim, act_dim).to(args.device)
        self.qf2_target = SoftQNetwork(obs_dim, act_dim).to(args.device)
        self.qf1_target.load_state_dict(self.qf1.state_dict())
        self.qf2_target.load_state_dict(self.qf2.state_dict())

        self.args = args
        self.rb = ReplayBuffer(
            args.buffer_size,
            gym.spaces.Box(-1, 1, shape=(obs_dim,), dtype=np.float32),
            gym.spaces.Box(-1, 1, shape=(act_dim,), dtype=np.float32),
            args.device,
            handle_timeout_termination=False
        )

        self.q_optimizer = optim.Adam(
            list(self.qf1.parameters()) + list(self.qf2.parameters()), lr=args.q_lr)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=args.policy_lr)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=args.device)
        self.alpha = self.log_alpha.exp().item()
        self.a_optimizer = optim.Adam([self.log_alpha], lr=args.q_lr)

    def update_critic(self, batch):
        obs, act, next_obs, rew, done = batch
        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor.get_action(next_obs)
            target_q = torch.min(
                self.qf1_target(next_obs, next_action),
                self.qf2_target(next_obs, next_action)
            )
            target_q = rew + self.args.gamma * (1 - done) * (target_q - self.alpha * next_log_prob)
        q1 = self.qf1(obs, act)
        q2 = self.qf2(obs, act)
        q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.q_optimizer.zero_grad()
        q_loss.backward()
        self.q_optimizer.step()

    def update_actor(self, batch):
        obs = batch[0]
        action, log_prob, _ = self.actor.get_action(obs)
        q1 = self.qf1(obs, action)
        q2 = self.qf2(obs, action)
        actor_loss = (self.alpha * log_prob - torch.min(q1, q2)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_prob + self.args.target_entropy).detach()).mean()
        self.a_optimizer.zero_grad()
        alpha_loss.backward()
        self.a_optimizer.step()
        self.alpha = self.log_alpha.exp().item()

    def save(self, path):
        torch.save(self.actor.state_dict(), path)

def load_csv_to_replaybuffer(csv_path: str, obs_dim: int, act_dim: int, device: str):
    df = pd.read_csv(csv_path)
    obs = np.array([ast.literal_eval(x) for x in df["obs_flat"]], dtype=np.float32)
    actions = df[["steering", "gas", "brake"]].values.astype(np.float32)
    next_obs = np.roll(obs, -1, axis=0)
    rewards = df["reward"].values.astype(np.float32)
    dones = np.zeros(len(df), dtype=bool)

    buffer = ReplayBuffer(len(df),
                          gym.spaces.Box(-1, 1, shape=(obs_dim,), dtype=np.float32),
                          gym.spaces.Box(-1, 1, shape=(act_dim,), dtype=np.float32),
                          device=device,
                          handle_timeout_termination=False)

    for i in range(len(df) - 1):
        buffer.add(obs[i], next_obs[i], actions[i], rewards[i], dones[i], {})
    return buffer

def train_on_real_csv(csv_path: str, model_path: str, train_steps: int = 5000):
    print(f"📥 Loading {csv_path}")
    df = pd.read_csv(csv_path)
    obs_dim = len(ast.literal_eval(df["obs_flat"].iloc[0]))
    act_dim = 3
    args = Args()
    agent = IQLearn(obs_dim, act_dim, args)
    buffer = load_csv_to_replaybuffer(csv_path, obs_dim, act_dim, args.device)
    print(f"🎓 Pretraining on {buffer.size()} samples...")

    for step in tqdm(range(train_steps)):
        batch = buffer.sample(args.batch_size)
        agent.update_critic(batch)
        if step % args.policy_frequency == 0:
            agent.update_actor(batch)

    agent.save(model_path)
    print(f"✅ Model saved to {model_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dataset_path", type=str, default="real_car_data.csv")
    parser.add_argument("--model_save_path", type=str, default="real_car_model.pth")
    parser.add_argument("--train_steps", type=int, default=5000)
    args = parser.parse_args()
    train_on_real_csv(args.save_dataset_path, args.model_save_path, args.train_steps)
