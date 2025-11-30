import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib

# Laad gelogde data
with open("deepracer.npy", "rb") as f:
    _ = np.load(f, allow_pickle=True)  # pos & size
    observations = np.load(f, allow_pickle=True)
    rewards = np.load(f, allow_pickle=True)
    actions = np.load(f, allow_pickle=True)
    _ = np.load(f, allow_pickle=True)  # terminated
    _ = np.load(f, allow_pickle=True)  # truncated

# Zet om naar numpy arrays
X = np.array(observations)
y = np.array(actions)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train MLP-regressor (neuraal netwerk)
model = MLPRegressor(hidden_layer_sizes=(64, 64), activation='relu', max_iter=500)
model.fit(X_train, y_train)

# Evaluatie
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Gemiddelde fout (MSE): {mse:.4f}")

# Model opslaan
joblib.dump(model, "deepracer_model.joblib")
print("Model opgeslagen als 'deepracer_model.joblib'")