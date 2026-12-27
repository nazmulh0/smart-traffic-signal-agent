"""Reproducible training and evaluation pipeline using Dhaka 2026 and LibSignal datasets."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from src.data import (
    CORRIDOR_FEATURE_COLUMNS,
    LIBSIGNAL_SCENARIOS,
    REAL_FEATURE_COLUMNS,
    load_dhaka_hourly_profiles,
    load_dhaka_metadata,
    load_dhaka_panel,
    load_libsignal_arrivals,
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

SCENARIO_LABELS = {
    "hangzhou_07h": "Hangzhou 07:00\n(1,848 veh)",
    "hangzhou_08h": "Hangzhou 08:00\n(2,231 veh, Peak)",
    "hangzhou_10h": "Hangzhou 10:00\n(2,021 veh, Unseen)",
    "cologne1": "Cologne 1\n(2,011 veh)",
}

TRAIN_SCENARIOS = ("hangzhou_07h", "hangzhou_08h", "cologne1")

PALETTE = {
    "fixed": "#7F8C8D",
    "perceptron": "#E67E22",
    "decision_tree": "#2980B9",
    "mlp": "#8E44AD",
    "q_learning": "#0F766E",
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
    tree = DecisionTree(max_depth=tree_depth, min_samples_split=20, max_thresholds=48).fit(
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


def _plot_dhaka_profiles(profiles: dict[str, list[float]]) -> None:
    hours = np.arange(24)
    all_mat = np.vstack(list(profiles.values()))
    city_mean = all_mat.mean(axis=0)
    city_p90 = np.quantile(all_mat, 0.90, axis=0)

    preferred = ["Abdullahpur", "Airport", "Mirpur_12", "Kuril_Bishwaroad", "Uttara"]
    selected = [name for name in preferred if name in profiles]
    colors = ["#DC2626", "#D97706", "#1D4ED8", "#7C3AED", "#0F766E"]

    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    for name, color in zip(selected, colors, strict=False):
        ax.plot(
            hours, profiles[name], "-o", lw=1.9, ms=3.5, color=color, label=name.replace("_", " ")
        )
    ax.plot(hours, city_mean, "--", lw=2.2, color="#111827", label="81-Corridor Mean")
    ax.fill_between(hours, city_mean, city_p90, color="#CBD5E1", alpha=0.35, label="Mean–P90 Band")
    ax.set_xticks(hours)
    ax.set_ylim(0.95, 2.82)
    ax.set_xlabel("Hour of Day (0–23, Dhaka Local Time)")
    ax.set_ylabel("Google Congestion Index (MCI)")
    ax.set_title("Real 2026 Dhaka Workday Congestion Profiles (81 Corridors, Zenodo 25203661)")
    ax.legend(ncol=4, fontsize=8.2, frameon=True, loc="upper left")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_dhaka_2026_profiles.png", dpi=160)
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
            ax.set_title(f"{name}\nAcc: {acc:.1%}" if row == 0 else f"Acc: {acc:.1%}")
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


def _plot_dhaka_results(
    bin_metrics: dict[str, Any],
    multi_metrics: dict[str, Any],
    bin_mlp: MLP,
    bin_perceptron: Perceptron,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))

    epochs = np.arange(1, len(bin_mlp.loss_history_) + 1)
    axes[0].plot(epochs, bin_mlp.loss_history_, color=PALETTE["mlp"], lw=2.2)
    ax_r = axes[0].twinx()
    ax_r.plot(
        epochs,
        [a * 100 for a in bin_mlp.acc_history_],
        color=PALETTE["q_learning"],
        ls="--",
        lw=1.8,
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss", color=PALETTE["mlp"])
    ax_r.set_ylabel("Train Accuracy (%)", color=PALETTE["q_learning"])
    axes[0].set_title("MLP Backprop Convergence (Dhaka 2026)")

    p_epochs = np.arange(1, len(bin_perceptron.error_history_) + 1)
    axes[1].plot(p_epochs, bin_perceptron.error_history_, color=PALETTE["perceptron"], lw=2.0)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Misclassified Samples / Epoch")
    axes[1].set_title("Perceptron Errors (Nonlinear Dhaka Data)")

    labels = ["Perceptron", "Decision Tree", "MLP Backprop"]
    keys = ["perceptron", "decision_tree", "mlp"]
    bin_acc = [bin_metrics[k]["accuracy"] * 100 for k in keys]
    multi_acc = [multi_metrics[k]["accuracy"] * 100 for k in keys]
    x = np.arange(len(labels))
    w = 0.34
    b1 = axes[2].bar(x - w / 2, bin_acc, w, color="#2980B9", label="Binary (2-class)")
    b2 = axes[2].bar(x + w / 2, multi_acc, w, color="#8E44AD", label="MCI Tiers (3-class)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=9)
    axes[2].set_ylim(0, 118)
    axes[2].set_ylabel("Test Accuracy (%)")
    axes[2].set_title("Dhaka 2026 Test Accuracy Comparison")
    axes[2].legend(loc="upper center", ncol=2, fontsize=8, frameon=True)
    for bar in (*b1, *b2):
        h = bar.get_height()
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.5,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_dhaka_training_and_benchmark.png", dpi=160)
    plt.close(fig)


def _moving_avg(values: list[float], window: int = 30) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def _plot_rl_results(agent: QLearningAgent, rl_benchmarks: dict[str, dict[str, Any]]) -> None:
    fig = plt.figure(figsize=(13.6, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.42, wspace=0.32)

    ax_rew = fig.add_subplot(gs[0, 0])
    ep = np.arange(1, len(agent.episode_rewards_) + 1)
    ax_rew.plot(ep, agent.episode_rewards_, color="#99F6E4", lw=0.7, alpha=0.8, label="Episode")
    ma = _moving_avg(agent.episode_rewards_, window=35)
    ax_rew.plot(
        np.arange(35, len(ep) + 1), ma, color=PALETTE["q_learning"], lw=2.2, label="35-ep MA"
    )
    ax_rew.set_xlabel("Episode (rotated across 3 real 8-lane flows)")
    ax_rew.set_ylabel("Total Reward")
    ax_rew.set_title("4-Phase Q-Learning Reward Convergence")
    ax_rew.legend(fontsize=8)

    # Top-right: 4x4 learned policy matrix when gap is large (gap_bucket=2, current not empty)
    ax_hm = fig.add_subplot(gs[0, 1])
    phase_short = ["NS-Str", "NS-Turn", "EW-Str", "EW-Turn"]
    best_mat = np.zeros((4, 4), dtype=np.int64)
    adv_mat = np.zeros((4, 4), dtype=np.float64)
    for cur_p in range(4):
        for dom_p in range(4):
            s = ((cur_p * 4 + dom_p) * 2 + 0) * 3 + 2
            q_vals = agent.q_table[s]
            best_a = int(np.argmax(q_vals))
            best_mat[cur_p, dom_p] = best_a
            adv_mat[cur_p, dom_p] = q_vals[best_a] - q_vals[cur_p]
    im = ax_hm.imshow(adv_mat, cmap="YlGnBu", vmin=0.0)
    ax_hm.grid(False)
    for r in range(4):
        for c in range(4):
            ax_hm.text(
                c,
                r,
                phase_short[best_mat[r, c]],
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="white" if adv_mat[r, c] > adv_mat.max() * 0.55 else "#0F172A",
            )
    ax_hm.set_xticks(range(4))
    ax_hm.set_yticks(range(4))
    ax_hm.set_xticklabels(phase_short, fontsize=8.5)
    ax_hm.set_yticklabels(phase_short, fontsize=8.5)
    ax_hm.set_xlabel("Heaviest Waiting Phase (argmax)")
    ax_hm.set_ylabel("Current Green Phase")
    ax_hm.set_title("Learned 4-Phase Action (Heavy Queue Gap >= 7)")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04, label="Advantage vs Stay")

    ax_bar = fig.add_subplot(gs[1, :])
    methods = [
        ("fixed", "Fixed 4-Phase"),
        ("perceptron", "Perceptron (4-class)"),
        ("decision_tree", "Decision Tree (4-class)"),
        ("mlp", "MLP Backprop (4-class)"),
        ("q_learning", "Q-Learning (4-phase RL)"),
    ]
    x = np.arange(len(LIBSIGNAL_SCENARIOS))
    width = 0.155
    ymax = max(
        rl_benchmarks[sc][m]["avg_wait_mean"] for sc in LIBSIGNAL_SCENARIOS for m, _ in methods
    )
    for idx, (m_key, m_label) in enumerate(methods):
        means = [rl_benchmarks[sc][m_key]["avg_wait_mean"] for sc in LIBSIGNAL_SCENARIOS]
        bars = ax_bar.bar(x + (idx - 2) * width, means, width, color=PALETTE[m_key], label=m_label)
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                h + ymax * 0.018,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([SCENARIO_LABELS[sc] for sc in LIBSIGNAL_SCENARIOS], fontsize=9.5)
    ax_bar.set_ylim(0, ymax * 1.24)
    ax_bar.set_ylabel("Avg Wait (15s steps / veh — lower is better)")
    ax_bar.set_title(
        "4-Phase Protected-Turn Benchmark on Real LibSignal Flows (8 Straight + Turning Lanes)"
    )
    ax_bar.legend(ncol=5, loc="upper center", fontsize=8.2, frameon=True)

    fig.subplots_adjust(left=0.085, right=0.96, top=0.93, bottom=0.10)
    fig.savefig(PLOTS_DIR / "04_q_learning_and_libsignal_benchmark.png", dpi=160)
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for old_plot in (
        "01_hourly_demand_profiles.png",
        "03_uci_training_and_benchmark.png",
        "04_q_learning_and_intersection_benchmark.png",
    ):
        old_path = PLOTS_DIR / old_plot
        if old_path.exists():
            old_path.unlink()

    _configure_matplotlib()

    print("[1/5] Loading real Dhaka 2026 spatiotemporal dataset...")
    meta_df = load_dhaka_metadata()
    profiles = load_dhaka_hourly_profiles()
    panel_df = load_dhaka_panel(max_samples=25000, seed=42)
    _plot_dhaka_profiles(profiles)

    dataset_summary = {
        "source": "Dhaka 2026 (Zenodo 10.5281/zenodo.25203661) + LibSignal",
        "raw_corridors": 81,
        "raw_timestamps": 8640,
        "total_valid_obs": 699513,
        "sampled_rows": int(len(panel_df)),
        "date_start": str(panel_df["date_time"].min()),
        "date_end": str(panel_df["date_time"].max()),
        "n_features": len(REAL_FEATURE_COLUMNS),
        "rainy_share": float(panel_df["is_rainy"].mean()),
        "binary_class_counts": {
            "Free-Flow (class=1)": int((panel_df["congestion_binary"] == 0).sum()),
            "Congested (class>=2)": int((panel_df["congestion_binary"] == 1).sum()),
        },
        "multiclass_counts": {
            "Low (MCI<1.08)": int((panel_df["congestion_level"] == 0).sum()),
            "Medium (1.08-1.619)": int((panel_df["congestion_level"] == 1).sum()),
            "High (MCI>=1.62)": int((panel_df["congestion_level"] == 2).sum()),
        },
        "libsignal_vehicles": {
            sc: int(load_libsignal_arrivals(sc).sum()) for sc in LIBSIGNAL_SCENARIOS
        },
        "libsignal_turning_vehicles": {
            sc: int(load_libsignal_arrivals(sc)[:, 1::2].sum()) for sc in LIBSIGNAL_SCENARIOS
        },
    }

    print("[2/5] Running linear vs nonlinear 2D classification benchmarks...")
    synthetic_results = _plot_boundaries()

    print("[3/5] Training Perceptron, Decision Tree, and MLP on Dhaka 2026...")
    bin_split = prepare_supervised_dataset(panel_df, task="binary", max_samples=15000, seed=42)
    bin_metrics, bin_models = _train_supervised_suite(
        bin_split.X_train,
        bin_split.y_train,
        bin_split.X_test,
        bin_split.y_test,
        n_classes=2,
        tree_depth=7,
        mlp_dims=(32, 16),
        mlp_epochs=65,
        seed=42,
    )

    multi_split = prepare_supervised_dataset(
        panel_df, task="multiclass", max_samples=15000, seed=42
    )
    multi_metrics, multi_models = _train_supervised_suite(
        multi_split.X_train,
        multi_split.y_train,
        multi_split.X_test,
        multi_split.y_test,
        n_classes=3,
        tree_depth=8,
        mlp_dims=(32, 16),
        mlp_epochs=75,
        seed=42,
    )
    _plot_dhaka_results(bin_metrics, multi_metrics, bin_models["mlp"], bin_models["perceptron"])

    print("[4/5] Training 4-phase Q-Learning & baselines on 8-lane LibSignal flows...")
    arrivals_map = {sc: load_libsignal_arrivals(sc) for sc in LIBSIGNAL_SCENARIOS}
    train_envs = [
        TrafficIntersectionEnv(arrivals_map[sc], scenario=sc, seed=42) for sc in TRAIN_SCENARIOS
    ]
    q_agent = QLearningAgent(
        n_states=TrafficIntersectionEnv.N_STATES,
        n_actions=TrafficIntersectionEnv.N_ACTIONS,
        alpha=0.18,
        alpha_end=0.015,
        gamma=0.90,
        epsilon_start=1.0,
        epsilon_end=0.02,
        epsilon_decay=0.994,
        seed=42,
    ).train(train_envs, episodes=900, seed=42)

    X_im, y_im, im_mean, im_std = collect_imitation_dataset(train_envs, episodes=60, seed=123)
    n_split = int(0.8 * len(y_im))
    ctrl_metrics, ctrl_models = _train_supervised_suite(
        X_im[:n_split],
        y_im[:n_split],
        X_im[n_split:],
        y_im[n_split:],
        n_classes=4,
        tree_depth=7,
        mlp_dims=(32, 16),
        mlp_epochs=80,
        seed=42,
    )

    controllers = {
        "fixed": FixedTimerController(),
        "perceptron": SupervisedController(ctrl_models["perceptron"], im_mean, im_std),
        "decision_tree": SupervisedController(ctrl_models["decision_tree"], im_mean, im_std),
        "mlp": SupervisedController(ctrl_models["mlp"], im_mean, im_std),
        "q_learning": q_agent,
    }

    rl_benchmarks: dict[str, dict[str, Any]] = {}
    for scenario in LIBSIGNAL_SCENARIOS:
        rl_benchmarks[scenario] = {}
        for name, ctrl in controllers.items():
            eval_env = TrafficIntersectionEnv(arrivals_map[scenario], scenario=scenario)
            summary = evaluate_controller(ctrl, eval_env, episodes=1, random_offset=False)
            rl_benchmarks[scenario][name] = asdict(summary)

    _plot_rl_results(q_agent, rl_benchmarks)

    print("[5/5] Saving artifacts/metrics.json and artifacts/models.json...")
    tree_bin: DecisionTree = bin_models["decision_tree"]
    corridor_records = {
        row["location"]: [float(row[c]) for c in CORRIDOR_FEATURE_COLUMNS]
        for _, row in meta_df.sort_values("location").iterrows()
    }
    metrics_payload = {
        "dataset": dataset_summary,
        "synthetic_2d": synthetic_results,
        "dhaka_binary": bin_metrics,
        "dhaka_multiclass": multi_metrics,
        "dhaka_binary_feature_importances": {
            feat: float(imp)
            for feat, imp in zip(REAL_FEATURE_COLUMNS, tree_bin.feature_importances_, strict=True)
        },
        "dhaka_binary_tree_rules": tree_bin.export_rules(
            bin_split.feature_names, bin_split.class_names, max_depth=3
        ),
        "controller_imitation_accuracy": {k: v["accuracy"] for k, v in ctrl_metrics.items()},
        "rl_benchmarks": rl_benchmarks,
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))

    models_payload = {
        "arrivals": {sc: arrivals_map[sc].tolist() for sc in LIBSIGNAL_SCENARIOS},
        "corridors": corridor_records,
        "corridor_feature_columns": CORRIDOR_FEATURE_COLUMNS,
        "q_agent": q_agent.to_dict(),
        "dhaka_binary": {
            "feature_names": list(bin_split.feature_names),
            "class_names": list(bin_split.class_names),
            "mean": bin_split.mean.tolist(),
            "std": bin_split.std.tolist(),
            "perceptron": bin_models["perceptron"].to_dict(),
            "decision_tree": bin_models["decision_tree"].to_dict(),
            "mlp": bin_models["mlp"].to_dict(),
        },
        "dhaka_multiclass": {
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

    print("\n=== SUMMARY (Dhaka 2026 + LibSignal) ===")
    for sc in LIBSIGNAL_SCENARIOS:
        fx_w = rl_benchmarks[sc]["fixed"]["avg_wait_mean"]
        rl_w = rl_benchmarks[sc]["q_learning"]["avg_wait_mean"]
        dt_w = rl_benchmarks[sc]["decision_tree"]["avg_wait_mean"]
        ml_w = rl_benchmarks[sc]["mlp"]["avg_wait_mean"]
        red = 100.0 * (fx_w - rl_w) / fx_w
        print(
            f"{sc:14s} | Fix={fx_w:.2f} | DT={dt_w:.2f} | "
            f"MLP={ml_w:.2f} | Q={rl_w:.2f} ({red:+.1f}%)"
        )
    print(
        "Dhaka Binary Acc:  "
        f"Perceptron={bin_metrics['perceptron']['accuracy']:.3f}, "
        f"DT={bin_metrics['decision_tree']['accuracy']:.3f}, "
        f"MLP={bin_metrics['mlp']['accuracy']:.3f}"
    )
    print(
        "Dhaka 3-Class Acc: "
        f"Perceptron={multi_metrics['perceptron']['accuracy']:.3f}, "
        f"DT={multi_metrics['decision_tree']['accuracy']:.3f}, "
        f"MLP={multi_metrics['mlp']['accuracy']:.3f}"
    )


if __name__ == "__main__":
    main()
