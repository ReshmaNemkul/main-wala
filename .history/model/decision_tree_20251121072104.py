import numpy as np
import json


class DecisionTreeRegressorCustom:
    def __init__(self, max_depth=5, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    # ---------------------------
    # Calculate Mean Squared Error
    # ---------------------------
    def mse(self, y):
        return np.var(y) * len(y)

    # ---------------------------
    # Find best split for a feature
    # ---------------------------
    def best_split(self, X, y):
        best_feature = None
        best_threshold = None
        best_error = float("inf")

        n_features = X.shape[1]

        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])

            for t in thresholds:
                left_mask = X[:, feature] <= t
                right_mask = X[:, feature] > t

                if len(y[left_mask]) == 0 or len(y[right_mask]) == 0:
                    continue

                error = self.mse(y[left_mask]) + self.mse(y[right_mask])

                if error < best_error:
                    best_error = error
                    best_feature = feature
                    best_threshold = t

        return best_feature, best_threshold, best_error

    # ---------------------------
    # Build decision tree recursively
    # ---------------------------
    def build_tree(self, X, y, depth=0):
        if len(y) < self.min_samples_split or depth >= self.max_depth:
            return float(np.mean(y))

        feature, threshold, _ = self.best_split(X, y)

        if feature is None:
            return float(np.mean(y))

        left_mask = X[:, feature] <= threshold
        right_mask = X[:, feature] > threshold

        return {
            "feature": feature,
            "threshold": float(threshold),
            "left": self.build_tree(X[left_mask], y[left_mask], depth + 1),
            "right": self.build_tree(X[right_mask], y[right_mask], depth + 1)
        }

    # ---------------------------
    # Train model
    # ---------------------------
    def fit(self, X, y):
        self.tree = self.build_tree(X, y)
        return self.tree

    # ---------------------------
    # Predict single value
    # ---------------------------
    def predict_one(self, node, x_row):
        if isinstance(node, float) or isinstance(node, int):
            return node

        feature = node["feature"]
        threshold = node["threshold"]

        if x_row[feature] <= threshold:
            return self.predict_one(node["left"], x_row)
        else:
            return self.predict_one(node["right"], x_row)

    # ---------------------------
    # Predict multiple values
    # ---------------------------
    def predict(self, X):
        return np.array([self.predict_one(self.tree, x_row) for x_row in X])

    # ---------------------------
    # Save tree to JSON
    # ---------------------------
    def save(self, filepath):
        with open(filepath, "w") as f:
            json.dump(self.tree, f, indent=4)

    # ---------------------------
    # Load tree from JSON
    # ---------------------------
    def load(self, filepath):
        with open(filepath, "r") as f:
            self.tree = json.load(f)
