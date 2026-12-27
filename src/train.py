"""Reproducible end-to-end training, evaluation, and plotting pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.data import (
    DEFAULT_DATASET_PATH,
    PROJECT_ROOT,
    REAL_FEATURE_COLUMNS,
    clean_traffic,
    compute_hourly_arrival_profiles,
    load_raw_traffic,
    make_synthetic_2d,
    prepare_supervised_dataset,
)
from src.models import MLP, DecisionTree, Perceptron, classification_metrics
from src.rl import (
    FixedTimerController,
    QLearningAgent,
    SupervisedController,
    TrafficIntersectionEnv,
    collect_imitation_dataset,
    evaluate_controller,
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

SCENARIOS = ("weekday_rush", "weekday_normal", "rainy_rush", "weekend")
SCENARIO_LABELS = {
    "weekday_rush": "Weekday Rush",
    "weekday_normal": "Weekday Normal",
    "rainy_rush": "Rainy Rush",
    "weekend": "Weekend",
}

PALETTE = {
    "fixed": "#7F8C8D",
    "perceptron": "#E67E22",
    "decision_tree": "#2980B9",
    "mlp": "#8E44AD",
    "q_learning": "#16A085",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFBFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def _train_supervised_suite(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    tree_depth: int,
    mlp_dims: tuple[int, ...],
    mlp_epochs: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    perceptron = Perceptron(learning_rate=0.02, max_epochs=35, seed=seed).fit(X_train, y_train)
    tree = DecisionTree(max_depth=tree_depth, min_samples_split=15, max_thresholds=48).fit(
        X_train, y_train
    )
    mlp = MLP(
        hidden_dims=mlp_dims,
        activation="tanh",
        learning_rate=0.06,
        momentum=0.85,
        l2=1e-4,
        epochs=mlp_epochs,
        batch_size=256,
        seed=seed,
    ).fit(X_train, y_train)

    metrics = {
        "perceptron": classification_metrics(y_test, perceptron.predict(X_test), n_classes),
        "decision_tree": classification_metrics(y_test, tree.predict(X_test), n_classes),
        "mlp": classification_metrics(y_test, mlp.predict(X_test), n_classes),
    }
    models = {
        "perceptron": perceptron,
        "decision_tree": tree,
        "mlp": mlp,
    }
    return metrics, models


def _plot_hourly_profiles(profiles: dict[str, np.ndarray], raw_hourly: np.ndarray) -> None:
    hours = np.arange(24)
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.plot(
        hours,
        profiles["weekday_normal"],
        "-o",
        color="#2980B9",
        lw=2.2,
        ms=4,
        label="Weekday Dry (UCI 492)",
    )
    ax.plot(
        hours, profiles["weekend"], "-s", color="#16A085", lw=2.2, ms=4, label="Weekend (UCI 492)"
    )
    ax.plot(
        hours,
        profiles["rainy_rush"],
        "--^",
        color="#8E44AD",
        lw=2.0,
        ms=4,
        label="Rainy Rush Scaled",
    )
    ax.axvspan(7, 10, color="#FDEBD0", alpha=0.5, label="Morning Peak")
    ax.axvspan(16, 19, color="#FADBD8", alpha=0.45, label="Evening Peak")
    ax.set_xticks(hours)
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Normalized Demand Ratio")
    ax.set_title(
        "Empirical 24-Hour Traffic Curves (UCI 492, Bimodal Rush Hours)"
        f" — Overall Peak: {int(raw_hourly.max()):,} veh/hr"
    )
    ax.legend(ncol=3, fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_hourly_demand_profiles.png", dpi=160)
    plt.close(fig)


def _plot_boundaries() -> dict[str, dict[str, float]]:
    kinds = ("linear", "xor", "circles")
    kind_titles = {
        "linear": "Linearly Separable",
        "xor": "Nonlinear XOR",
        "circles": "Nonlinear Concentric Circles",
    }
    model_names = ("Perceptron", "Decision Tree", "MLP (Backprop)")
    cmap_bg = ListedColormap(["#DCEEFB", "#FDE2DC"])
    cmap_pts = ListedColormap(["#1B4F72", "#922B21"])

    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.2))
    results: dict[str, dict[str, float]] = {}

    for row, kind in enumerate(kinds):
        split = make_synthetic_2d(kind=kind, n_samples=400, seed=42, noise=0.14)
        models = [
            Perceptron(learning_rate=0.05, max_epochs=50, seed=42).fit(
                split.X_train, split.y_train
            ),
            DecisionTree(max_depth=5, min_samples_split=5).fit(split.X_train, split.y_train),
            MLP(
                hidden_dims=(16, 8),
                activation="tanh",
                learning_rate=0.08,
                epochs=140,
                batch_size=64,
                seed=42,
            ).fit(split.X_train, split.y_train),
        ]

        x_min, x_max = split.X_train[:, 0].min() - 0.6, split.X_train[:, 0].max() + 0.6
        y_min, y_max = split.X_train[:, 1].min() - 0.6, split.X_train[:, 1].max() + 0.6
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
        grid = np.c_[xx.ravel(), yy.ravel()]

        results[kind] = {}
        for col, (name, model) in enumerate(zip(model_names, models, strict=True)):
            ax = axes[row, col]
            zz = model.predict(grid).reshape(xx.shape)
            acc = model.score(split.X_test, split.y_test)
            key = ["perceptron", "decision_tree", "mlp"][col]
            results[kind][key] = acc

            ax.contourf(xx, yy, zz, cmap=cmap_bg, alpha=0.85)
            ax.scatter(
                split.X_test[:, 0],
                split.X_test[:, 1],
                c=split.y_test,
                cmap=cmap_pts,
                edgecolors="white",
                linewidths=0.5,
                s=24,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{name}\nAcc: {acc:.1%}")
            else:
                ax.set_title(f"Acc: {acc:.1%}")
            if col == 0:
                ax.set_ylabel(kind_titles[kind], fontweight="bold")

    fig.suptitle(
        "Linear vs Nonlinear Classification: Perceptron Failure vs Decision Tree & MLP",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(PLOTS_DIR / "02_linear_vs_nonlinear_boundaries.png", dpi=160)
    plt.close(fig)
    return results


def _plot_uci_results(
    bin_metrics: dict[str, Any],
    multi_metrics: dict[str, Any],
    bin_mlp: MLP,
    bin_perceptron: Perceptron,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1))

    # Panel 1: MLP Backpropagation loss curve
    epochs = np.arange(1, len(bin_mlp.loss_history_) + 1)
    axes[0].plot(epochs, bin_mlp.loss_history_, color=PALETTE["mlp"], lw=2.2, label="Train CE Loss")
    ax_r = axes[0].twinx()
    ax_r.plot(
        epochs,
        [a * 100 for a in bin_mlp.acc_history_],
        color=PALETTE["q_learning"],
        ls="--",
        lw=1.8,
        label="Train Acc (%)",
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss", color=PALETTE["mlp"])
    ax_r.set_ylabel("Accuracy (%)", color=PALETTE["q_learning"])
    axes[0].set_title("MLP Backprop Convergence (UCI Binary)")

    # Panel 2: Perceptron error curve showing oscillation on nonlinear real data
    p_epochs = np.arange(1, len(bin_perceptron.error_history_) + 1)
    axes[1].plot(p_epochs, bin_perceptron.error_history_, color=PALETTE["perceptron"], lw=2.0)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Misclassified Samples / Epoch")
    axes[1].set_title("Perceptron Errors (Nonlinear UCI Data)")

    # Panel 3: Test accuracy comparison across binary & 3-class tasks
    labels = ["Perceptron", "Decision Tree", "MLP Backprop"]
    keys = ["perceptron", "decision_tree", "mlp"]
    bin_acc = [bin_metrics[k]["accuracy"] * 100 for k in keys]
    multi_acc = [multi_metrics[k]["accuracy"] * 100 for k in keys]
    x = np.arange(len(labels))
    w = 0.34
    b1 = axes[2].bar(x - w / 2, bin_acc, w, color="#2980B9", label="Binary (2-class)")
    b2 = axes[2].bar(x + w / 2, multi_acc, w, color="#8E44AD", label="Congestion (3-class)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=9)
    axes[2].set_ylim(0, 120)
    axes[2].set_ylabel("Test Accuracy (%)")
    axes[2].set_title("UCI 492 Test Accuracy Comparison")
    axes[2].legend(loc="upper center", ncol=2, fontsize=8, frameon=True)
    for bar in (*b1, *b2):
        h = bar.get_height()
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_uci_training_and_benchmark.png", dpi=160)
    plt.close(fig)


def _moving_avg(values: list[float], window: int = 25) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def _plot_rl_results(agent: QLearningAgent, rl_benchmarks: dict[str, dict[str, Any]]) -> None:
    fig = plt.figure(figsize=(13.6, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.12], hspace=0.40, wspace=0.48)

    # Top-left: Q-Learning reward curve
    ax_rew = fig.add_subplot(gs[0, 0])
    ep = np.arange(1, len(agent.episode_rewards_) + 1)
    ax_rew.plot(ep, agent.episode_rewards_, color="#A3E4D7", lw=0.8, alpha=0.8, label="Episode")
    ma = _moving_avg(agent.episode_rewards_, window=30)
    ax_rew.plot(
        np.arange(30, len(ep) + 1), ma, color=PALETTE["q_learning"], lw=2.2, label="30-ep MA"
    )
    ax_rew.set_xlabel("Episode")
    ax_rew.set_ylabel("Total Reward")
    ax_rew.set_title("Q-Learning Reward Convergence")
    ax_rew.legend(fontsize=8)

    # Top-middle & top-right: Learned policy heatmaps (Q(Switch) - Q(Keep))
    for phase_idx, phase_name in enumerate(("NS Green", "EW Green")):
        ax_hm = fig.add_subplot(gs[0, 1 + phase_idx])
        adv = np.zeros((5, 5), dtype=np.float64)
        for ns_b in range(5):
            for ew_b in range(5):
                s = (ns_b * 5 + ew_b) * 2 + phase_idx
                adv[ns_b, ew_b] = agent.q_table[s, 1] - agent.q_table[s, 0]
        vmax = max(float(np.abs(adv).max()), 1.0)
        im = ax_hm.imshow(adv, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        for r in range(5):
            for c in range(5):
                label = "S" if adv[r, c] > 0 else "K"
                ax_hm.text(c, r, label, ha="center", va="center", fontsize=8, fontweight="bold")
        ax_hm.set_xticks(range(5))
        ax_hm.set_yticks(range(5))
        ax_hm.set_xticklabels(["0", "1–4", "5–10", "11–18", "19+"], fontsize=8)
        ax_hm.set_yticklabels(["0", "1–4", "5–10", "11–18", "19+"], fontsize=8)
        ax_hm.set_xlabel("EW Queue Bucket")
        ax_hm.set_ylabel("NS Queue Bucket")
        ax_hm.set_title(f"{phase_name} Policy (S=Switch, K=Keep)", fontsize=10)
        fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.05)

    # Bottom wide: Wait-time comparison across all 4 scenarios
    ax_bar = fig.add_subplot(gs[1, :])
    methods = [
        ("fixed", "Fixed Timer"),
        ("perceptron", "Perceptron"),
        ("decision_tree", "Decision Tree"),
        ("mlp", "MLP (Backprop)"),
        ("q_learning", "Q-Learning (RL)"),
    ]
    x = np.arange(len(SCENARIOS))
    width = 0.155
    for idx, (m_key, m_label) in enumerate(methods):
        means = [rl_benchmarks[sc][m_key]["avg_wait_mean"] for sc in SCENARIOS]
        stds = [rl_benchmarks[sc][m_key]["avg_wait_std"] for sc in SCENARIOS]
        offset = (idx - 2) * width
        bars = ax_bar.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=2.5,
            color=PALETTE[m_key],
            label=m_label,
        )
        for bar, err in zip(bars, stds, strict=True):
            h = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                h + err + 0.65,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([SCENARIO_LABELS[sc] for sc in SCENARIOS], fontsize=10)
    ax_bar.set_ylim(0, 48)
    ax_bar.set_ylabel("Avg Wait Time (steps / vehicle — lower is better)")
    ax_bar.set_title("4-Way Intersection Policy Benchmark Across Scenarios (30 Unseen Seeds)")
    ax_bar.legend(ncol=5, loc="upper left", fontsize=8.5, frameon=True)

    fig.subplots_adjust(left=0.06, right=0.96, top=0.93, bottom=0.08)
    fig.savefig(PLOTS_DIR / "04_q_learning_and_intersection_benchmark.png", dpi=160)
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib()

    print("[1/5] Loading and cleaning UCI 492 traffic dataset...")
    raw_df = load_raw_traffic(DEFAULT_DATASET_PATH)
    clean_df = clean_traffic(raw_df)
    profiles = compute_hourly_arrival_profiles(clean_df)
    raw_hourly = clean_df.groupby("hour")["traffic_volume"].mean().to_numpy(dtype=np.float64)
    _plot_hourly_profiles(profiles, raw_hourly)

    dataset_summary = {
        "source": "UCI ML Repository ID 492 (Metro Interstate Traffic Volume)",
        "raw_rows": int(len(raw_df)),
        "cleaned_rows": int(len(clean_df)),
        "date_start": str(clean_df["date_time"].min()),
        "date_end": str(clean_df["date_time"].max()),
        "binary_class_counts": {
            "Free-Flow (<3400)": int((clean_df["congestion_binary"] == 0).sum()),
            "Congested (>=3400)": int((clean_df["congestion_binary"] == 1).sum()),
        },
        "multiclass_counts": {
            "Low (<2200)": int((clean_df["congestion_level"] == 0).sum()),
            "Medium (2200-4599)": int((clean_df["congestion_level"] == 1).sum()),
            "High (>=4600)": int((clean_df["congestion_level"] == 2).sum()),
        },
        "volume_stats": {
            "min": int(clean_df["traffic_volume"].min()),
            "median": float(clean_df["traffic_volume"].median()),
            "mean": float(clean_df["traffic_volume"].mean()),
            "max": int(clean_df["traffic_volume"].max()),
        },
    }

    print("[2/5] Running linear vs nonlinear 2D classification benchmarks...")
    synthetic_results = _plot_boundaries()

    print("[3/5] Training Perceptron, Decision Tree, and MLP on UCI 492...")
    bin_split = prepare_supervised_dataset(clean_df, task="binary", max_samples=12000, seed=42)
    bin_metrics, bin_models = _train_supervised_suite(
        bin_split.X_train,
        bin_split.y_train,
        bin_split.X_test,
        bin_split.y_test,
        n_classes=2,
        tree_depth=6,
        mlp_dims=(32, 16),
        mlp_epochs=60,
        seed=42,
    )

    multi_split = prepare_supervised_dataset(
        clean_df, task="multiclass", max_samples=12000, seed=42
    )
    multi_metrics, multi_models = _train_supervised_suite(
        multi_split.X_train,
        multi_split.y_train,
        multi_split.X_test,
        multi_split.y_test,
        n_classes=3,
        tree_depth=7,
        mlp_dims=(32, 16),
        mlp_epochs=70,
        seed=42,
    )
    _plot_uci_results(bin_metrics, multi_metrics, bin_models["mlp"], bin_models["perceptron"])

    print("[4/5] Training Q-Learning agent and supervised intersection controllers...")
    train_env = TrafficIntersectionEnv(
        profiles["weekday_rush"], scenario="weekday_rush", episode_steps=240, seed=42
    )
    q_agent = QLearningAgent(
        alpha=0.20,
        alpha_end=0.02,
        gamma=0.90,
        epsilon_start=1.0,
        epsilon_end=0.03,
        epsilon_decay=0.992,
        seed=42,
    ).train(train_env, episodes=700, seed=42)

    X_im, y_im, im_mean, im_std = collect_imitation_dataset(
        TrafficIntersectionEnv(
            profiles["weekday_rush"], scenario="weekday_rush", episode_steps=240
        ),
        episodes=35,
        seed=123,
    )
    n_split = int(0.8 * len(y_im))
    ctrl_metrics, ctrl_models = _train_supervised_suite(
        X_im[:n_split],
        y_im[:n_split],
        X_im[n_split:],
        y_im[n_split:],
        n_classes=2,
        tree_depth=6,
        mlp_dims=(24, 12),
        mlp_epochs=80,
        seed=42,
    )

    controllers = {
        "fixed": FixedTimerController(cycle_steps=6),
        "perceptron": SupervisedController(ctrl_models["perceptron"], im_mean, im_std),
        "decision_tree": SupervisedController(ctrl_models["decision_tree"], im_mean, im_std),
        "mlp": SupervisedController(ctrl_models["mlp"], im_mean, im_std),
        "q_learning": q_agent,
    }

    rl_benchmarks: dict[str, dict[str, Any]] = {}
    for scenario in SCENARIOS:
        rl_benchmarks[scenario] = {}
        for name, ctrl in controllers.items():
            eval_env = TrafficIntersectionEnv(
                profiles[scenario], scenario=scenario, episode_steps=240
            )
            summary = evaluate_controller(ctrl, eval_env, episodes=30, base_seed=1000)
            rl_benchmarks[scenario][name] = asdict(summary)

    _plot_rl_results(q_agent, rl_benchmarks)

    print("[5/5] Saving artifacts/metrics.json and artifacts/models.json...")
    tree_bin: DecisionTree = bin_models["decision_tree"]
    metrics_payload = {
        "dataset": dataset_summary,
        "synthetic_2d": synthetic_results,
        "uci_binary": bin_metrics,
        "uci_multiclass": multi_metrics,
        "uci_binary_feature_importances": {
            feat: float(imp)
            for feat, imp in zip(REAL_FEATURE_COLUMNS, tree_bin.feature_importances_, strict=True)
        },
        "uci_binary_tree_rules": tree_bin.export_rules(
            bin_split.feature_names, bin_split.class_names, max_depth=3
        ),
        "controller_imitation_accuracy": {k: v["accuracy"] for k, v in ctrl_metrics.items()},
        "rl_benchmarks": rl_benchmarks,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))

    models_payload = {
        "profiles": {k: v.tolist() for k, v in profiles.items()},
        "q_agent": q_agent.to_dict(),
        "uci_binary": {
            "feature_names": list(bin_split.feature_names),
            "class_names": list(bin_split.class_names),
            "mean": bin_split.mean.tolist(),
            "std": bin_split.std.tolist(),
            "perceptron": bin_models["perceptron"].to_dict(),
            "decision_tree": bin_models["decision_tree"].to_dict(),
            "mlp": bin_models["mlp"].to_dict(),
        },
        "uci_multiclass": {
            "feature_names": list(multi_split.feature_names),
            "class_names": list(multi_split.class_names),
            "mean": multi_split.mean.tolist(),
            "std": multi_split.std.tolist(),
            "perceptron": multi_models["perceptron"].to_dict(),
            "decision_tree": multi_models["decision_tree"].to_dict(),
            "mlp": multi_models["mlp"].to_dict(),
        },
        "controller_clones": {
            "mean": im_mean.tolist(),
            "std": im_std.tolist(),
            "perceptron": ctrl_models["perceptron"].to_dict(),
            "decision_tree": ctrl_models["decision_tree"].to_dict(),
            "mlp": ctrl_models["mlp"].to_dict(),
        },
    }
    (ARTIFACTS_DIR / "models.json").write_text(json.dumps(models_payload))

    print("\n=== SUMMARY ===")
    for sc in SCENARIOS:
        fx_w = rl_benchmarks[sc]["fixed"]["avg_wait_mean"]
        rl_w = rl_benchmarks[sc]["q_learning"]["avg_wait_mean"]
        reduction = 100.0 * (fx_w - rl_w) / fx_w
        print(f"{SCENARIO_LABELS[sc]:16s} | Fixed={fx_w:.2f} | Q={rl_w:.2f} ({reduction:+.1f}%)")
    print(
        "UCI Binary Acc:   "
        f"Perceptron={bin_metrics['perceptron']['accuracy']:.3f}, "
        f"DT={bin_metrics['decision_tree']['accuracy']:.3f}, "
        f"MLP={bin_metrics['mlp']['accuracy']:.3f}"
    )
    print(
        "UCI 3-Class Acc:  "
        f"Perceptron={multi_metrics['perceptron']['accuracy']:.3f}, "
        f"DT={multi_metrics['decision_tree']['accuracy']:.3f}, "
        f"MLP={multi_metrics['mlp']['accuracy']:.3f}"
    )


if __name__ == "__main__":
    main()
