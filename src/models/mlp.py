"""From-scratch NumPy Multi-Layer Perceptron with analytical backpropagation."""

from __future__ import annotations

from typing import Any

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


class MLP:
    """Fully connected neural network trained with softmax cross-entropy and backpropagation."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (32, 16),
        activation: str = "tanh",
        learning_rate: float = 0.05,
        momentum: float = 0.85,
        l2: float = 1e-4,
        epochs: int = 80,
        batch_size: int = 256,
        seed: int = 42,
    ) -> None:
        if activation not in ("tanh", "relu"):
            raise ValueError(f"Unsupported activation '{activation}'. Expected 'tanh' or 'relu'.")
        self.hidden_dims = tuple(hidden_dims)
        self.activation = activation
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.l2 = l2
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        self.classes_: np.ndarray = np.array([], dtype=np.int64)
        self.weights_: list[np.ndarray] = []
        self.biases_: list[np.ndarray] = []
        self.loss_history_: list[float] = []
        self.acc_history_: list[float] = []

    def _init_params(self, input_dim: int, num_classes: int) -> None:
        rng = np.random.default_rng(self.seed)
        dims = [input_dim, *self.hidden_dims, num_classes]
        self.weights_ = []
        self.biases_ = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:], strict=True):
            if self.activation == "relu":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights_.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases_.append(np.zeros((1, fan_out), dtype=np.float64))

    def _activate(self, z: np.ndarray) -> np.ndarray:
        return np.tanh(z) if self.activation == "tanh" else np.maximum(0.0, z)

    def _activate_grad(self, z: np.ndarray, a: np.ndarray) -> np.ndarray:
        if self.activation == "tanh":
            return 1.0 - a * a
        return (z > 0.0).astype(np.float64)

    def _forward(self, X: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
        activations = [X]
        pre_activations: list[np.ndarray] = []
        curr = X
        for w, b in zip(self.weights_[:-1], self.biases_[:-1], strict=True):
            z = curr @ w + b
            pre_activations.append(z)
            curr = self._activate(z)
            activations.append(curr)

        logits = curr @ self.weights_[-1] + self.biases_[-1]
        pre_activations.append(logits)
        probs = _softmax(logits)
        activations.append(probs)
        return pre_activations, activations, probs

    def compute_loss_and_grads(
        self, X: np.ndarray, y_idx: np.ndarray
    ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        """Compute cross-entropy + L2 loss and analytical backpropagation gradients."""
        n_samples = len(X)
        pre_acts, acts, probs = self._forward(X)

        clipped = np.clip(probs[np.arange(n_samples), y_idx], 1e-12, 1.0)
        ce_loss = float(-np.mean(np.log(clipped)))
        reg_loss = 0.5 * self.l2 * sum(float(np.sum(w * w)) for w in self.weights_)
        total_loss = ce_loss + reg_loss

        # Output layer gradient: dL/d(logits) = (probs - one_hot(y)) / N
        d_z = probs.copy()
        d_z[np.arange(n_samples), y_idx] -= 1.0
        d_z /= n_samples

        grad_w: list[np.ndarray] = [np.empty_like(w) for w in self.weights_]
        grad_b: list[np.ndarray] = [np.empty_like(b) for b in self.biases_]

        for layer in range(len(self.weights_) - 1, -1, -1):
            grad_w[layer] = acts[layer].T @ d_z + self.l2 * self.weights_[layer]
            grad_b[layer] = np.sum(d_z, axis=0, keepdims=True)
            if layer > 0:
                d_a = d_z @ self.weights_[layer].T
                d_z = d_a * self._activate_grad(pre_acts[layer - 1], acts[layer])

        return total_loss, grad_w, grad_b

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLP:
        """Train the network with mini-batch SGD + momentum using backpropagation."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("Expected 2D feature matrix X and matching 1D target vector y.")

        self.classes_ = np.unique(y)
        y_idx = np.searchsorted(self.classes_, y)
        self._init_params(input_dim=X.shape[1], num_classes=len(self.classes_))

        vel_w = [np.zeros_like(w) for w in self.weights_]
        vel_b = [np.zeros_like(b) for b in self.biases_]
        rng = np.random.default_rng(self.seed)

        self.loss_history_ = []
        self.acc_history_ = []
        n_samples = len(X)
        bs = min(self.batch_size, n_samples)

        for _ in range(self.epochs):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, bs):
                batch_idx = order[start : start + bs]
                _, grad_w, grad_b = self.compute_loss_and_grads(X[batch_idx], y_idx[batch_idx])
                for layer in range(len(self.weights_)):
                    vel_w[layer] = self.momentum * vel_w[layer] - self.learning_rate * grad_w[layer]
                    vel_b[layer] = self.momentum * vel_b[layer] - self.learning_rate * grad_b[layer]
                    self.weights_[layer] += vel_w[layer]
                    self.biases_[layer] += vel_b[layer]

            epoch_loss, _, _ = self.compute_loss_and_grads(X, y_idx)
            preds = self.classes_[np.argmax(self.predict_proba(X), axis=1)]
            self.loss_history_.append(epoch_loss)
            self.acc_history_.append(float(np.mean(preds == y)))

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Compute softmax class probabilities."""
        X = np.asarray(X, dtype=np.float64)
        _, _, probs = self._forward(X)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict discrete class labels."""
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute classification accuracy."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize trained weights and metadata to a JSON-compatible dictionary."""
        return {
            "hidden_dims": list(self.hidden_dims),
            "activation": self.activation,
            "learning_rate": self.learning_rate,
            "momentum": self.momentum,
            "l2": self.l2,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "classes": self.classes_.tolist(),
            "weights": [w.tolist() for w in self.weights_],
            "biases": [b.tolist() for b in self.biases_],
            "loss_history": self.loss_history_,
            "acc_history": self.acc_history_,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MLP:
        """Restore a trained MLP from a dictionary."""
        model = cls(
            hidden_dims=tuple(int(d) for d in data["hidden_dims"]),
            activation=str(data["activation"]),
            learning_rate=float(data["learning_rate"]),
            momentum=float(data["momentum"]),
            l2=float(data["l2"]),
            epochs=int(data["epochs"]),
            batch_size=int(data["batch_size"]),
            seed=int(data["seed"]),
        )
        model.classes_ = np.asarray(data["classes"], dtype=np.int64)
        model.weights_ = [np.asarray(w, dtype=np.float64) for w in data["weights"]]
        model.biases_ = [np.asarray(b, dtype=np.float64) for b in data["biases"]]
        model.loss_history_ = [float(x) for x in data["loss_history"]]
        model.acc_history_ = [float(x) for x in data["acc_history"]]
        return model
