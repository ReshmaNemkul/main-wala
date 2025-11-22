import numpy as np
import pandas as pd
import json
from model.decision_tree import DecisionTreeRegressorCustom

# -----------------------------
# Load Dataset
# -----------------------------
DATA_PATH = "data/dataset.csv"  # Make sure your CSV has columns: Bedroom, Bathroom, Floors, Area_Aana, Price
FEATURES = ["Bedroom", "Bathroom", "Floors", "Area_Aana"]
TARGET = "Price"

df = pd.read_csv(DATA_PATH)

X = df[FEATURES].values
y = df[TARGET].values

# -----------------------------
# Train Custom Decision Tree
# -----------------------------
tree_model = DecisionTreeRegressorCustom(max_depth=5, min_samples_split=5)
tree_model.fit(X, y)

# -----------------------------
# Save Trained Tree
# -----------------------------
SAVE_PATH = "model/saved_tree.json"
tree_model.save(SAVE_PATH)
print(f"Decision Tree trained and saved to {SAVE_PATH}")

# -----------------------------
# Save Feature Order
# -----------------------------
FEATURE_ORDER_PATH = "data/feature_columns.json"
with open(FEATURE_ORDER_PATH, "w") as f:
    json.dump(FEATURES, f, indent=4)

print(f"Feature order saved to {FEATURE_ORDER_PATH}")
