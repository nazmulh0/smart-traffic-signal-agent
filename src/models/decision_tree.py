"""From-scratch NumPy CART Decision Tree classifier using Gini impurity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class _Node:
    """Internal binary split node or leaf prediction node."""

    prediction: int
    counts: list[int]
    feature_idx: int | None = None
    threshold: float | None = None
    left: _Node | None = None
    right: _Node | None = None

    @property
    def is_leaf(self) -> bool:
        return self.feature_idx is None or self.left is None or self.right is None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"prediction": int(self.prediction), "counts": self.counts}
        if not self.is_leaf and self.left is not None and self.right is not None:
            data["feature_idx"] = int(self.feature_idx)
            data["threshold"] = float(self.threshold)
            data["left"] = self.left.to_dict()
            data["right"] = self.right.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _Node:
        if "left" in data and "right" in data:
            return cls(
                prediction=int(data["prediction"]),
                counts=[int(c) for c in data["counts"]],
                feature_idx=int(data["feature_idx"]),
                threshold=float(data["threshold"]),
                left=cls.from_dict(data["left"]),
                right=cls.from_dict(data["right"]),
            )
        return cls(prediction=int(data["prediction"]), counts=[int(c) for c in data["counts"]])


class DecisionTree:
    """Gini-impurity CART Decision Tree with fast percentile-candidate splitting."""

    def __init__(
        self, max_depth: int = 6, min_samples_split: int = 10, max_thresholds: int = 64
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_thresholds = max_thresholds
        self.classes_: np.ndarray = np.array([], dtype=np.int64)
        self.n_features_: int = 0
        self.feature_importances_: np.ndarray = np.array([], dtype=np.float64)
        self.root_: _Node | None = None

    @staticmethod
    def _gini_from_counts(counts: np.ndarray) -> float:
        total = float(counts.sum())
        if total <= 0.0:
            return 0.0
        probs = counts / total
        return float(1.0 - np.sum(probs * probs))

    def _candidate_thresholds(self, values: np.ndarray) -> np.ndarray:
        unique_vals = np.unique(values)
        if len(unique_vals) <= 1:
            return np.array([], dtype=np.float64)
        if len(unique_vals) <= self.max_thresholds + 1:
            return 0.5 * (unique_vals[:-1] + unique_vals[1:])
        quantiles = np.linspace(0.0, 1.0, self.max_thresholds + 2)[1:-1]
        return np.unique(np.quantile(values, quantiles))

    def _best_split(
        self, X: np.ndarray, y_idx: np.ndarray, n_classes: int
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        parent_counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        parent_gini = self._gini_from_counts(parent_counts)

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        for feat in range(n_features):
            col = X[:, feat]
            thresholds = self._candidate_thresholds(col)
            if len(thresholds) == 0:
                continue

            for thresh in thresholds:
                left_mask = col <= thresh
                n_left = int(left_mask.sum())
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue

                left_counts = np.bincount(y_idx[left_mask], minlength=n_classes).astype(np.float64)
                right_counts = parent_counts - left_counts
                weighted_gini = (n_left / n_samples) * self._gini_from_counts(left_counts) + (
                    n_right / n_samples
                ) * self._gini_from_counts(right_counts)
                gain = parent_gini - weighted_gini
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = float(thresh)

        return best_feat, best_thresh, best_gain

    def _build(self, X: np.ndarray, y_idx: np.ndarray, depth: int, total_n: int) -> _Node:
        n_classes = len(self.classes_)
        counts = np.bincount(y_idx, minlength=n_classes)
        pred_idx = int(np.argmax(counts))
        pred_label = int(self.classes_[pred_idx])

        is_pure = int(np.count_nonzero(counts)) <= 1
        if depth >= self.max_depth or len(y_idx) < self.min_samples_split or is_pure:
            return _Node(prediction=pred_label, counts=counts.tolist())

        feat, thresh, gain = self._best_split(X, y_idx, n_classes)
        if feat is None or thresh is None:
            return _Node(prediction=pred_label, counts=counts.tolist())

        self.feature_importances_[feat] += (len(y_idx) / total_n) * gain
        left_mask = X[:, feat] <= thresh
        left = self._build(X[left_mask], y_idx[left_mask], depth + 1, total_n)
        right = self._build(X[~left_mask], y_idx[~left_mask], depth + 1, total_n)
        return _Node(
            prediction=pred_label,
            counts=counts.tolist(),
            feature_idx=feat,
            threshold=thresh,
            left=left,
            right=right,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> DecisionTree:
        """Fit the CART decision tree using Gini impurity reduction."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("Expected 2D feature matrix X and matching 1D target vector y.")

        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_, dtype=np.float64)

        y_idx = np.searchsorted(self.classes_, y)
        self.root_ = self._build(X, y_idx, depth=0, total_n=len(y))

        imp_sum = float(self.feature_importances_.sum())
        if imp_sum > 0.0:
            self.feature_importances_ /= imp_sum
        return self

    def _predict_row_proba(self, row: np.ndarray) -> np.ndarray:
        node = self.root_
        if node is None:
            raise RuntimeError("DecisionTree must be fitted before calling predict.")
        while not node.is_leaf:
            assert node.feature_idx is not None and node.threshold is not None
            assert node.left is not None and node.right is not None
            node = node.left if row[node.feature_idx] <= node.threshold else node.right
        counts = np.asarray(node.counts, dtype=np.float64)
        return counts / max(float(counts.sum()), 1.0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return empirical class probabilities at the reached leaf for each sample."""
        X = np.asarray(X, dtype=np.float64)
        return np.vstack([self._predict_row_proba(row) for row in X])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for samples in X."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute classification accuracy."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def export_rules(
        self,
        feature_names: tuple[str, ...] | list[str],
        class_names: tuple[str, ...] | list[str],
        max_depth: int = 3,
    ) -> list[str]:
        """Export human-readable IF-THEN rules up to max_depth for report and UI display."""
        if self.root_ is None:
            return []
        lines: list[str] = []

        def walk(node: _Node, depth: int, prefix: str) -> None:
            indent = "  " * depth
            label_idx = int(np.searchsorted(self.classes_, node.prediction))
            label = class_names[label_idx]
            total = sum(node.counts)
            if node.is_leaf or depth >= max_depth:
                lines.append(f"{indent}{prefix}THEN class = {label} (n={total})")
                return
            assert node.feature_idx is not None and node.threshold is not None
            assert node.left is not None and node.right is not None
            feat = feature_names[node.feature_idx]
            lines.append(f"{indent}{prefix}IF {feat} <= {node.threshold:.3f}:")
            walk(node.left, depth + 1, "")
            lines.append(f"{indent}{prefix}ELSE ({feat} > {node.threshold:.3f}):")
            walk(node.right, depth + 1, "")

        walk(self.root_, 0, "")
        return lines

    def to_dict(self) -> dict[str, Any]:
        """Serialize tree structure to a JSON-compatible dictionary."""
        if self.root_ is None:
            raise RuntimeError("Cannot serialize an unfitted DecisionTree.")
        return {
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "max_thresholds": self.max_thresholds,
            "classes": self.classes_.tolist(),
            "n_features": self.n_features_,
            "feature_importances": self.feature_importances_.tolist(),
            "root": self.root_.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecisionTree:
        """Restore a trained DecisionTree from a dictionary."""
        tree = cls(
            max_depth=int(data["max_depth"]),
            min_samples_split=int(data["min_samples_split"]),
            max_thresholds=int(data["max_thresholds"]),
        )
        tree.classes_ = np.asarray(data["classes"], dtype=np.int64)
        tree.n_features_ = int(data["n_features"])
        tree.feature_importances_ = np.asarray(data["feature_importances"], dtype=np.float64)
        tree.root_ = _Node.from_dict(data["root"])
        return tree
