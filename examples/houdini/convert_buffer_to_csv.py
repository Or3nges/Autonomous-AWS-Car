import numpy as np
import pandas as pd
import cv2

def convert_buffer_to_csv(buffer, output_csv="real_car_data.csv"):
    print("Converting buffer to CSV...")
    records = []
    for i in range(len(buffer.observations["image"])):
        img = buffer.observations["image"][i]
        last_actions = buffer.observations["last_actions"][i]
        steering = last_actions[-1]
        gas = last_actions[0]
        obs_flat = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (32, 32)).flatten() / 255.0
        edge_flat = cv2.resize(cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 50, 150), (32, 32)).flatten() / 255.0
        label = "off-track" if np.count_nonzero(img[:, :, 1] > 150) > 1000 else "on-track"
        records.append({
            "step": i,
            "steering": float(steering),
            "gas": float(gas),
            "brake": 0.0,
            "label": label,
            "obs_flat": obs_flat.tolist(),
            "edges_flat": edge_flat.tolist(),
            "reward": 0.0
        })
    pd.DataFrame(records).to_csv(output_csv, index=False)
    print(f"Saved {len(records)} steps to {output_csv}")