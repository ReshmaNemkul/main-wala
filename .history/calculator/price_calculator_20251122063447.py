# calculator/price_calculator.py
import json
import numpy as np
from model.decision_tree import DecisionTreeRegressorCustom  # your custom tree

# -----------------------------
# Load feature columns
# -----------------------------
FEATURE_PATH = "data/feature_columns.json"  # ordered features for model
# with open(FEATURE_PATH, "r") as f:
#     FEATURE_COLUMNS = json.load(f)
with open(FEATURE_PATH, "r") as f:
    FEATURE_COLUMNS = json.load(f)["features"]  # <-- fix here

# -----------------------------
# Load mappings for categorical features
# -----------------------------
with open("data/neighborhood_mapping.json", "r") as f:
    NEIGHBORHOOD_MAP = json.load(f).get("Neighborhood", {})

# If you want, you can add other categorical mappings here like RoadType, Face, City
# ...

# -----------------------------
# Helper to build feature vector
# -----------------------------
def build_feature_vector(user_input: dict) -> list:
    """
    Converts user input into numeric feature vector for model.
    Mandatory features: Bedroom, Bathroom, Floors, Area_Aana, Neighborhood
    Optional features: other flags (yes=1, no=0)
    """
    # Initialize vector with defaults
    entity_defaults = {col: 0 for col in FEATURE_COLUMNS}

    # Mandatory features
    entity_defaults["Bedroom"] = user_input.get("Bedroom", 0)
    entity_defaults["Bathroom"] = user_input.get("Bathroom", 0)
    entity_defaults["Floors"] = user_input.get("Floors", 0)
    entity_defaults["Area_Aana"] = user_input.get("Area_Aana", 0)

    # Neighborhood mapping
    neighborhood_name = user_input.get("Neighborhood", "").strip()
    entity_defaults["Neighborhood_encoded"] = NEIGHBORHOOD_MAP.get(neighborhood_name, 0)

    # Optional flags
    for col in FEATURE_COLUMNS:
        if col not in ["Bedroom", "Bathroom", "Floors", "Area_Aana", "Neighborhood_encoded"]:
            val = user_input.get(col)
            if val is not None:
                entity_defaults[col] = int(val)  # assume yes=1, no=0

    # Return as ordered list
    return [entity_defaults[col] for col in FEATURE_COLUMNS]

# -----------------------------
# Load trained tree
# -----------------------------
TREE_PATH = "model/saved_tree_26.json"
decision_tree = DecisionTreeRegressorCustom()
decision_tree.load(TREE_PATH)

# -----------------------------
# Predict function
# -----------------------------
def predict_price(user_input: dict) -> float:
    """
    user_input: dictionary with mandatory + optional inputs
    returns: predicted price as float
    """
    feature_vector = build_feature_vector(user_input)
    feature_array = np.array([feature_vector])  # model expects 2D array
    predicted_price = decision_tree.predict(feature_array)[0]
    return round(predicted_price, 2)


# -----------------------------
# Quick test
# -----------------------------
if __name__ == "__main__":
    sample_input = {
        "Bedroom": 3,
        "Bathroom": 2,
        "Floors": 2,
        "Area_Aana": 8,
        "Neighborhood": "Imadol",
        "Has_Solar_water": 1,
        "Has_Parking": 1
    }
    price = predict_price(sample_input)
    print(f"Predicted Price: NPR {price:,}")
