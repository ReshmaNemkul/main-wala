# model/decision_tree.py

import numpy as np
import json

class DecisionTreeNode:
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTreeRegressor:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.root = None
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def fit(self, X, y):
        self.root = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth):
        num_samples, num_features = X.shape

        # Stopping condition
        if depth >= self.max_depth or num_samples < self.min_samples_split:
            return DecisionTreeNode(value=float(np.mean(y)))

        best_feature, best_threshold, best_mse = None, None, float("inf")

        for feature_index in range(num_features):
            thresholds = np.unique(X[:, feature_index])
            for threshold in thresholds:
                left_mask = X[:, feature_index] <= threshold
                right_mask = X[:, feature_index] > threshold

                if sum(left_mask) == 0 or sum(right_mask) == 0:
                    continue

                mse = self._calculate_mse(y[left_mask], y[right_mask])
                if mse < best_mse:
                    best_mse = mse
                    best_feature = feature_index
                    best_threshold = threshold

        # If no valid split found → leaf
        if best_feature is None:
            return DecisionTreeNode(value=float(np.mean(y)))

        left_mask = X[:, best_feature] <= best_threshold
        right_mask = X[:, best_feature] > best_threshold

        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        return DecisionTreeNode(feature_index=best_feature,
                                threshold=float(best_threshold),
                                left=left_child,
                                right=right_child)

    def _calculate_mse(self, left_y, right_y):
        total_samples = len(left_y) + len(right_y)
        return (len(left_y) * np.var(left_y) + len(right_y) * np.var(right_y)) / total_samples

    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature_index] <= node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)

    # -------- Save/Load -------- #

    def save_tree(self, path):
        def node_to_dict(node):
            if node.value is not None:
                return {"value": node.value}
            return {
                "feature_index": node.feature_index,
                "threshold": node.threshold,
                "left": node_to_dict(node.left),
                "right": node_to_dict(node.right),
            }

        with open(path, "w") as f:
            json.dump(node_to_dict(self.root), f, indent=4)

    def load_tree(self, path):
        def dict_to_node(d):
            if "value" in d:
                return DecisionTreeNode(value=d["value"])
            return DecisionTreeNode(
                feature_index=d["feature_index"],
                threshold=d["threshold"],
                left=dict_to_node(d["left"]),
                right=dict_to_node(d["right"])
            )

        with open(path, "r") as f:
            tree_dict = json.load(f)

        self.root = dict_to_node(tree_dict)

    # Required by your calculator
    def save(self, path):
        self.save_tree(path)

    def load(self, path):
        self.load_tree(path)


# Alias for your price_calculator import
class DecisionTreeRegressorCustom(DecisionTreeRegressor):
    pass
