import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ast
import random

def visualize_random_samples(csv_path: str, num_samples: int = 5):
    """
    Loads manual_driving_data.csv and displays random grayscale + edge pairs with labels and actions.
    """
    df = pd.read_csv(csv_path)
    total = len(df)
    if total == 0:
        print("⚠️ No data found in CSV.")
        return

    indices = random.sample(range(total), min(num_samples, total))

    for idx in indices:
        row = df.iloc[idx]
        obs = np.array(ast.literal_eval(row["obs_flat"])).reshape(32, 32)
        edges = np.array(ast.literal_eval(row["edges_flat"])).reshape(32, 32)

        plt.figure(figsize=(6, 3))
        plt.suptitle(f"Step {row['step']} | Label: {row['label']} | Action: [{row['steering']:.2f}, {row['gas']:.2f}, {row['brake']:.2f}]", fontsize=10)

        plt.subplot(1, 2, 1)
        plt.imshow(obs, cmap="gray")
        plt.title("Grayscale Obs")
        plt.axis("off")

        plt.subplot(1, 2, 2)
        plt.imshow(edges, cmap="gray")
        plt.title("Canny Edges")
        plt.axis("off")

        plt.tight_layout()
        plt.show()

# Example usage:
# visualize_random_samples("manual_driving_data.csv", num_samples=3)
