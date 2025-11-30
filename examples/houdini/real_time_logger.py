import os
import csv
import cv2
import numpy as np
from datetime import datetime

class RealTimeLogger:
    def __init__(self, output_dir="robot_logs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.frames_dir = os.path.join(output_dir, "frames")
        self.edges_dir = os.path.join(output_dir, "edges")
        os.makedirs(self.frames_dir, exist_ok=True)
        os.makedirs(self.edges_dir, exist_ok=True)
        self.csv_path = os.path.join(output_dir, "log.csv")
        self.csv_file = open(self.csv_path, "w", newline="")
        self.csv_writer = csv.DictWriter(self.csv_file, fieldnames=[
            "timestamp", "steering", "gas", "brake", "label", "frame_path", "edges_path"
        ])
        self.csv_writer.writeheader()
        self.step = 0

    def label_frame(self, image):
        r, g, b = cv2.split(image)
        green = (g > 150) & (g > r + 20) & (g > b + 20)
        grayish = (np.abs(r - g) < 15) & (np.abs(r - b) < 15)
        return "off-track" if np.count_nonzero(green) > np.count_nonzero(grayish) * 0.5 else "on-track"

    def process_edges(self, image):
        return cv2.Canny(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), 50, 150)

    def log(self, frame, action):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        fpath = os.path.join(self.frames_dir, f"frame_{self.step:05}.png")
        epath = os.path.join(self.edges_dir, f"edge_{self.step:05}.png")
        label = self.label_frame(frame)
        edge = self.process_edges(frame)
        cv2.imwrite(fpath, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        cv2.imwrite(epath, edge)
        self.csv_writer.writerow({
            "timestamp": timestamp,
            "steering": float(action[0]),
            "gas": float(action[1]),
            "brake": float(action[2]),
            "label": label,
            "frame_path": fpath,
            "edges_path": epath
        })
        self.step += 1

    def close(self):
        self.csv_file.close()
        print(f"✅ Log saved to {self.csv_path}")
