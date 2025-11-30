# manual_drive_and_collect.py
# Allows manual driving in CarRacing-v2 using keyboard controls
# Logs state, action, label, and frame data to CSV + PNG

import gymnasium as gym
import numpy as np
import cv2
import pygame
import os
import pandas as pd
import time

# File and folder setup
DATASET_CSV = "c:/deepracer/manual_driving_data.csv"
FRAMES_DIR = "c:/deepracer/manual_frames"
EDGES_DIR = "c:/deepracer/manual_edges"
os.makedirs(FRAMES_DIR, exist_ok=True)
os.makedirs(EDGES_DIR, exist_ok=True)

# Environment
env = gym.make("CarRacing-v2", render_mode="rgb_array")
obs, _ = env.reset(seed=42)

# Pygame setup
pygame.init()
screen = pygame.display.set_mode((100, 100))
pygame.display.set_caption("Manual Control")

def get_keys():
    pygame.event.pump()
    keys = pygame.key.get_pressed()
    return {
        "up": keys[pygame.K_UP] or keys[pygame.K_w],
        "down": keys[pygame.K_DOWN] or keys[pygame.K_s],
        "left": keys[pygame.K_LEFT] or keys[pygame.K_a],
        "right": keys[pygame.K_RIGHT] or keys[pygame.K_d],
        "quit": keys[pygame.K_ESCAPE],
    }

def keys_to_action(keys):
    steering = -1.0 if keys["left"] else (1.0 if keys["right"] else 0.0)
    gas = 1.0 if keys["up"] else 0.0
    brake = 1.0 if keys["down"] else 0.0
    return np.array([steering, gas, brake], dtype=np.float32)

def label_frame(frame):
    r, g, b = cv2.split(frame)
    green_mask = (g > 150) & (g > r + 20) & (g > b + 20)
    gray_mask = (np.abs(r - g) < 15) & (np.abs(r - b) < 15) & (np.abs(g - b) < 15)
    return "off-track" if np.count_nonzero(green_mask) > np.count_nonzero(gray_mask) * 0.5 else "on-track"

def process_edges(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, 50, 150)

records = []
step = 0
clock = pygame.time.Clock()
print("🚗 Manual driving started. Use WASD or arrows. Press ESC to quit.")

try:
    while True:
        keys = get_keys()
        if keys["quit"]:
            print("🛑 ESC pressed. Exiting...")
            break

        action = keys_to_action(keys)
        next_obs, reward, terminated, truncated, info = env.step(action)
        frame = env.render()
        label = label_frame(frame)
        edges = process_edges(frame)

        combined = np.hstack((frame, cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)))
        cv2.imshow("Car | Left: RGB | Right: Edges", combined)
        if cv2.waitKey(1) & 0xFF == 27:
            break

        cv2.imwrite(f"{FRAMES_DIR}/frame_{step:05}.png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{EDGES_DIR}/edge_{step:05}.png", edges)

        obs_gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY), (32, 32)).flatten() / 255.0
        edges_resized = cv2.resize(edges, (32, 32)).flatten() / 255.0

        records.append({
            "step": step,
            "steering": action[0],
            "gas": action[1],
            "brake": action[2],
            "label": label,
            "obs_flat": obs_gray.tolist(),
            "edges_flat": edges_resized.tolist(),
            "reward": float(reward),
        })

        if terminated or truncated:
            print("🔁 Restarting episode")
            obs, _ = env.reset()

        step += 1
        clock.tick(30)

except KeyboardInterrupt:
    print("🛑 Interrupted. Saving...")

finally:
    df = pd.DataFrame(records)
    df.to_csv(DATASET_CSV, index=False)
    print(f"✅ Saved {len(records)} steps to {DATASET_CSV}")
    print(f"🖼️ Frames in '{FRAMES_DIR}' | Edges in '{EDGES_DIR}'")
    cv2.destroyAllWindows()
    pygame.quit()
    env.close()