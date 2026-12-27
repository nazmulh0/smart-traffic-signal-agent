"""From-scratch supervised learning models: Perceptron, Decision Tree, and MLP."""

from __future__ import annotations

import numpy as np

from src.models.decision_tree import DecisionTree
from src.models.mlp import MLP
from src.models.perceptron import Perceptron


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> dict[str, object]:
    """Compute accuracy, macro-F1, and confusion matrix without external ML libraries."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for true_cls, pred_cls in zip(yt, yp, strict=True):
        cm[true_cls, pred_cls] += 1

    f1_scores: list[float] = []
    for c in range(n_classes):
        tp = float(cm[c, c])
        denom = float(cm[c, :].sum() + cm[:, c].sum())
        f1_scores.append((2.0 * tp / denom) if denom > 0.0 else 0.0)

    return {
        "accuracy": float(np.mean(yt == yp)),
        "macro_f1": float(np.mean(f1_scores)),
        "confusion_matrix": cm.tolist(),
    }


__all__ = ["DecisionTree", "MLP", "Perceptron", "classification_metrics"]
