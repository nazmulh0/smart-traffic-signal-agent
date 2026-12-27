"""Unit tests for from-scratch Perceptron, Decision Tree, and MLP (gradient check)."""

import numpy as np

from src.data import make_synthetic_2d
from src.models import MLP, DecisionTree, Perceptron, classification_metrics


def test_perceptron_solves_linear_and_fails_xor() -> None:
    lin = make_synthetic_2d("linear", n_samples=240, seed=42)
    p_lin = Perceptron(learning_rate=0.05, max_epochs=40, seed=42).fit(lin.X_train, lin.y_train)
    assert p_lin.score(lin.X_test, lin.y_test) >= 0.95
    assert p_lin.error_history_[-1] == 0

    xor = make_synthetic_2d("xor", n_samples=320, seed=42, noise=0.14)
    p_xor = Perceptron(learning_rate=0.05, max_epochs=40, seed=42).fit(xor.X_train, xor.y_train)
    # Single linear hyperplane cannot separate XOR well.
    assert p_xor.score(xor.X_test, xor.y_test) < 0.72

    restored = Perceptron.from_dict(p_lin.to_dict())
    assert np.array_equal(restored.predict(lin.X_test), p_lin.predict(lin.X_test))


def test_mlp_backprop_matches_numerical_gradient() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(12, 4))
    y = rng.integers(0, 3, size=12)

    mlp = MLP(hidden_dims=(5, 4), activation="tanh", l2=1e-3, seed=7)
    mlp._init_params(input_dim=4, num_classes=3)
    _, grad_w, grad_b = mlp.compute_loss_and_grads(X, y)

    eps = 1e-6
    for layer in range(len(mlp.weights_)):
        w = mlp.weights_[layer]
        for i in range(w.shape[0]):
            for j in range(w.shape[1]):
                old = w[i, j]
                w[i, j] = old + eps
                loss_pos, _, _ = mlp.compute_loss_and_grads(X, y)
                w[i, j] = old - eps
                loss_neg, _, _ = mlp.compute_loss_and_grads(X, y)
                w[i, j] = old
                num_grad = (loss_pos - loss_neg) / (2.0 * eps)
                assert np.isclose(grad_w[layer][i, j], num_grad, rtol=1e-5, atol=1e-7)

        b = mlp.biases_[layer]
        for j in range(b.shape[1]):
            old = b[0, j]
            b[0, j] = old + eps
            loss_pos, _, _ = mlp.compute_loss_and_grads(X, y)
            b[0, j] = old - eps
            loss_neg, _, _ = mlp.compute_loss_and_grads(X, y)
            b[0, j] = old
            num_grad = (loss_pos - loss_neg) / (2.0 * eps)
            assert np.isclose(grad_b[layer][0, j], num_grad, rtol=1e-5, atol=1e-7)


def test_mlp_and_decision_tree_solve_nonlinear_xor() -> None:
    xor = make_synthetic_2d("xor", n_samples=360, seed=42, noise=0.14)

    mlp = MLP(hidden_dims=(16, 8), activation="tanh", learning_rate=0.08, epochs=120, batch_size=64)
    mlp.fit(xor.X_train, xor.y_train)
    assert mlp.score(xor.X_test, xor.y_test) >= 0.92
    assert mlp.loss_history_[-1] < mlp.loss_history_[0]

    # Greedy Gini CART needs depth >= 5 on symmetric XOR because centered root splits have ~0 gain.
    tree = DecisionTree(max_depth=5, min_samples_split=5).fit(xor.X_train, xor.y_train)
    assert tree.score(xor.X_test, xor.y_test) >= 0.90
    rules = tree.export_rules(xor.feature_names, xor.class_names, max_depth=3)
    assert len(rules) >= 2

    restored_mlp = MLP.from_dict(mlp.to_dict())
    restored_tree = DecisionTree.from_dict(tree.to_dict())
    assert np.array_equal(restored_mlp.predict(xor.X_test), mlp.predict(xor.X_test))
    assert np.array_equal(restored_tree.predict(xor.X_test), tree.predict(xor.X_test))


def test_classification_metrics_and_multiclass_perceptron() -> None:
    rng = np.random.default_rng(1)
    centers = np.array([[-3.0, -3.0], [3.0, -2.0], [0.0, 3.0]])
    X = np.vstack([c + rng.normal(scale=0.5, size=(30, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 30)

    model = Perceptron(learning_rate=0.05, max_epochs=30, seed=1).fit(X, y)
    preds = model.predict(X)
    metrics = classification_metrics(y, preds, n_classes=3)
    assert metrics["accuracy"] >= 0.95
    assert metrics["macro_f1"] >= 0.95
    assert np.asarray(metrics["confusion_matrix"]).shape == (3, 3)
