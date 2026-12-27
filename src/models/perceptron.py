"""From-scratch NumPy Rosenblatt Perceptron (binary and one-vs-rest multiclass)."""

from __future__ import annotations

from typing import Any

import numpy as np


class Perceptron:
    """Linear threshold classifier trained with the classic Perceptron update rule."""

    def __init__(self, learning_rate: float = 0.01, max_epochs: int = 50, seed: int = 42) -> None:
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.seed = seed
        self.classes_: np.ndarray = np.array([], dtype=np.int64)
        self.weights_: np.ndarray = np.array([], dtype=np.float64)
        self.bias_: np.ndarray = np.array([], dtype=np.float64)
        self.error_history_: list[int] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> Perceptron:
        """Fit a single hyperplane (binary) or one-vs-rest hyperplanes (multiclass)."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("Expected 2D feature matrix X and matching 1D target vector y.")

        self.classes_ = np.unique(y)
        n_samples, n_features = X.shape
        n_models = 1 if len(self.classes_) == 2 else len(self.classes_)

        self.weights_ = np.zeros((n_models, n_features), dtype=np.float64)
        self.bias_ = np.zeros(n_models, dtype=np.float64)
        self.error_history_ = []

        rng = np.random.default_rng(self.seed)
        targets = (
            np.where(y == self.classes_[1], 1.0, -1.0)[None, :]
            if n_models == 1
            else np.vstack([np.where(y == c, 1.0, -1.0) for c in self.classes_])
        )

        # Track the best weights seen so far (pocket trick) so non-separable data stays usable.
        best_w = self.weights_.copy()
        best_b = self.bias_.copy()
        best_errors = n_samples * n_models + 1

        for _ in range(self.max_epochs):
            order = rng.permutation(n_samples)
            epoch_errors = 0
            for idx in order:
                xi = X[idx]
                for m in range(n_models):
                    yi = targets[m, idx]
                    activation = float(np.dot(self.weights_[m], xi) + self.bias_[m])
                    if yi * activation <= 0.0:
                        self.weights_[m] += self.learning_rate * yi * xi
                        self.bias_[m] += self.learning_rate * yi
                        epoch_errors += 1

            self.error_history_.append(epoch_errors)
            if epoch_errors < best_errors:
                best_errors = epoch_errors
                best_w = self.weights_.copy()
                best_b = self.bias_.copy()
            if epoch_errors == 0:
                break

        self.weights_ = best_w
        self.bias_ = best_b
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return signed linear margin scores."""
        X = np.asarray(X, dtype=np.float64)
        scores = X @ self.weights_.T + self.bias_
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict discrete class labels."""
        scores = self.decision_function(X)
        if len(self.classes_) == 2:
            idx = (scores >= 0.0).astype(np.int64)
        else:
            idx = np.argmax(scores, axis=1)
        return self.classes_[idx]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute classification accuracy."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize model parameters to a JSON-compatible dictionary."""
        return {
            "learning_rate": self.learning_rate,
            "max_epochs": self.max_epochs,
            "seed": self.seed,
            "classes": self.classes_.tolist(),
            "weights": self.weights_.tolist(),
            "bias": self.bias_.tolist(),
            "error_history": self.error_history_,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Perceptron:
        """Restore a trained Perceptron from a dictionary."""
        model = cls(
            learning_rate=float(data["learning_rate"]),
            max_epochs=int(data["max_epochs"]),
            seed=int(data["seed"]),
        )
        model.classes_ = np.asarray(data["classes"], dtype=np.int64)
        model.weights_ = np.asarray(data["weights"], dtype=np.float64)
        model.bias_ = np.asarray(data["bias"], dtype=np.float64)
        model.error_history_ = [int(x) for x in data["error_history"]]
        return model
