# model/decision_tree.py

import numpy as np
import json

class DecisionTreeNode:
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index  # Index of feature to split on
        self.threshold = threshold          # Threshold value for split
        self.left = left                    # Left child node
        self.right = right                  # Right child node
        self.value = value                  # Prediction value if leaf node

class DecisionTreeRegressor:
    def __init__(self, max_depth=5, min_samples_split=2):
        self.root = None
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def fit(self, X, y):
        """Build the tree from the dataset"""
        self.root = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth):
        num_samples, num_features = X.shape
        if depth >= self.max_depth or num_samples < self.min_samples_split:
            return DecisionTreeNode(value=np.mean(y))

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

        if best_feature is None:
            return DecisionTreeNode(value=np.mean(y))

        left_mask = X[:, best_feature] <= best_threshold
        right_mask = X[:, best_feature] > best_threshold
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        return DecisionTreeNode(feature_index=best_feature, threshold=best_threshold,
                                left=left_child, right=right_child)

    def _calculate_mse(self, left_y, right_y):
        total_samples = len(left_y) + len(right_y)
        mse = (len(left_y) * np.var(left_y) + len(right_y) * np.var(right_y)) / total_samples
        return mse

    def predict(self, X):
        """Predict values for X"""
        return np.array([self._predict_sample(x, self.root) for x in X])

    def _predict_sample(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature_index] <= node.threshold:
            return self._predict_sample(x, node.left)
        else:
            return self._predict_sample(x, node.right)

    def save_tree(self, file_path):
        """Save tree structure as JSON"""
        def node_to_dict(node):
            if node is None:
                return None
            if node.value is not None:
                return {"value": node.value}
            return {
                "feature_index": node.feature_index,
                "threshold": node.threshold,
                "left": node_to_dict(node.left),
                "right": node_to_dict(node.right)
            }
        with open(file_path, "w") as f:
            json.dump(node_to_dict(self.root), f, indent=4)

    def load_tree(self, file_path):
        """Load tree structure from JSON"""
        def dict_to_node(d):
            if "value" in d:
                return DecisionTreeNode(value=d["value"])
            left = dict_to_node(d["left"]) if d.get("left") else None
            right = dict_to_node(d["right"]) if d.get("right") else None
            return DecisionTreeNode(feature_index=d["feature_index"], threshold=d["threshold"],
                                    left=left, right=right)
        with open(file_path, "r") as f:
            tree_dict = json.load(f)
        self.root = dict_to_node(tree_dict)
