"""Interactive Streamlit dashboard: Dhaka 2026 + LibSignal Traffic Signal Agent (CSE 4111 Exp 7)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap

from src.data import REAL_FEATURE_COLUMNS, make_synthetic_2d
from src.models import MLP, DecisionTree, Perceptron
from src.rl import (
    FixedTimerController,
    QLearningAgent,
    StepInfo,
    SupervisedController,
    TrafficIntersectionEnv,
    rollout_trace,
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
PLOTS = ARTIFACTS / "plots"

SCENARIO_LABELS = {
    "hangzhou_07h": "Hangzhou 07:00 (1,848 real veh)",
    "hangzhou_08h": "Hangzhou 08:00 (2,231 real veh, Peak)",
    "hangzhou_10h": "Hangzhou 10:00 (2,021 real veh, Unseen)",
    "cologne1": "Cologne 1 (2,011 real veh)",
}

CONTROLLER_LABELS = {
    "q_learning": "Q-Learning (Autonomous RL)",
    "mlp": "MLP (Backpropagation)",
    "decision_tree": "Decision Tree (CART)",
    "perceptron": "Perceptron (Linear)",
    "fixed": "Fixed Timer (6-step cycle)",
}

BUCKET_LABELS = ["0", "1–6", "7–14", "15–26", "27+"]

st.set_page_config(
    page_title="Smart Traffic Signal Agent — Dhaka 2026 + LibSignal",
    page_icon="🚦",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text())
    models_raw = json.loads((ARTIFACTS / "models.json").read_text())
    return metrics, models_raw


def build_controllers(models_raw: dict[str, Any]) -> dict[str, Any]:
    clones = models_raw["controller_clones"]
    mean = np.asarray(clones["mean"], dtype=np.float64)
    std = np.asarray(clones["std"], dtype=np.float64)
    return {
        "q_learning": QLearningAgent.from_dict(models_raw["q_agent"]),
        "mlp": SupervisedController(MLP.from_dict(clones["mlp"]), mean, std),
        "decision_tree": SupervisedController(
            DecisionTree.from_dict(clones["decision_tree"]), mean, std
        ),
        "perceptron": SupervisedController(Perceptron.from_dict(clones["perceptron"]), mean, std),
        "fixed": FixedTimerController(cycle_steps=6),
    }


def render_intersection_svg(info: StepInfo, title: str, step_idx: int, total_steps: int) -> str:
    """Build a crisp inline SVG 4-way intersection with queued vehicle icons."""
    n_q, s_q, e_q, w_q = info.queues
    ns_green = info.phase == 0
    ns_color = "#10B981" if ns_green else "#EF4444"
    ew_color = "#EF4444" if ns_green else "#10B981"
    phase_text = "NS GREEN" if ns_green else "EW GREEN"

    cars: list[str] = []
    for i in range(min(n_q, 10)):
        y = 112 - i * 10
        cars.append(f'<rect x="163" y="{y}" width="12" height="7" rx="2" fill="#38BDF8"/>')
    for i in range(min(s_q, 10)):
        y = 221 + i * 10
        cars.append(f'<rect x="185" y="{y}" width="12" height="7" rx="2" fill="#38BDF8"/>')
    for i in range(min(w_q, 10)):
        x = 112 - i * 10
        cars.append(f'<rect x="{x}" y="185" width="7" height="12" rx="2" fill="#FBBF24"/>')
    for i in range(min(e_q, 10)):
        x = 221 + i * 10
        cars.append(f'<rect x="{x}" y="163" width="7" height="12" rx="2" fill="#FBBF24"/>')

    mins, secs = divmod(info.tick * 15, 60)
    cars_svg = "\n".join(cars)
    status_line = (
        '<text x="180" y="346" text-anchor="middle" font-size="11" '
        'font-weight="700" fill="#D97706">SWITCHED (clearance loss)</text>'
        if info.switched
        else f'<text x="180" y="346" text-anchor="middle" font-size="11" fill="#64748B">'
        f"Minute {mins:02d}:{secs:02d} • Tick {step_idx + 1}/{total_steps}</text>"
    )

    return f"""
    <svg viewBox="0 0 360 360" width="100%" style="max-width:390px;background:#F1F5F9;
         border-radius:14px;border:1px solid #CBD5E1;display:block;margin:auto;">
      <rect x="140" y="0" width="80" height="360" fill="#334155"/>
      <rect x="0" y="140" width="360" height="80" fill="#334155"/>
      <line x1="180" y1="0" x2="180" y2="140" stroke="#F8FAFC" stroke-dasharray="8 8"
            stroke-width="2"/>
      <line x1="180" y1="220" x2="180" y2="360" stroke="#F8FAFC" stroke-dasharray="8 8"
            stroke-width="2"/>
      <line x1="0" y1="180" x2="140" y2="180" stroke="#F8FAFC" stroke-dasharray="8 8"
            stroke-width="2"/>
      <line x1="220" y1="180" x2="360" y2="180" stroke="#F8FAFC" stroke-dasharray="8 8"
            stroke-width="2"/>
      <rect x="140" y="140" width="80" height="80" fill="#1E293B"/>
      <circle cx="180" cy="130" r="8" fill="{ns_color}" stroke="#0F172A" stroke-width="2"/>
      <circle cx="180" cy="230" r="8" fill="{ns_color}" stroke="#0F172A" stroke-width="2"/>
      <circle cx="130" cy="180" r="8" fill="{ew_color}" stroke="#0F172A" stroke-width="2"/>
      <circle cx="230" cy="180" r="8" fill="{ew_color}" stroke="#0F172A" stroke-width="2"/>
      {cars_svg}
      <text x="180" y="18" text-anchor="middle" font-size="12" font-weight="700"
            fill="#0F172A">{title}</text>
      <text x="180" y="184" text-anchor="middle" font-size="10" font-weight="700"
            fill="#F8FAFC">{phase_text}</text>
      <rect x="234" y="16" width="110" height="24" rx="6" fill="#0F172A"/>
      <text x="289" y="32" text-anchor="middle" font-size="11" font-weight="600"
            fill="#F8FAFC">Total Q: {info.total_queue}</text>
      <text x="122" y="54" text-anchor="end" font-size="12" font-weight="700"
            fill="#0F172A">N: {n_q}</text>
      <text x="238" y="314" text-anchor="start" font-size="12" font-weight="700"
            fill="#0F172A">S: {s_q}</text>
      <text x="24" y="130" text-anchor="start" font-size="12" font-weight="700"
            fill="#0F172A">W: {w_q}</text>
      <text x="336" y="238" text-anchor="end" font-size="12" font-weight="700"
            fill="#0F172A">E: {e_q}</text>
      {status_line}
    </svg>
    """


def _render_live_tab(models_raw: dict[str, Any], controllers: dict[str, Any]) -> None:
    st.subheader("Side-by-Side Real LibSignal Intersection Replay")
    st.caption(
        "Replays exact camera/loop-detector vehicle arrivals binned into 240 ticks of 15 seconds. "
        "Hangzhou 10:00 is held out (unseen during Q-Learning training)."
    )

    c1, c2, c3 = st.columns([1.6, 1.2, 1.2])
    scenario = c1.selectbox(
        "Real Intersection Stream",
        options=list(SCENARIO_LABELS),
        index=1,
        format_func=lambda k: SCENARIO_LABELS[k],
    )
    primary_key = c2.selectbox(
        "Agent A (Left)",
        options=list(CONTROLLER_LABELS),
        index=0,
        format_func=lambda k: CONTROLLER_LABELS[k],
    )
    compare_key = c3.selectbox(
        "Agent B (Right)",
        options=list(CONTROLLER_LABELS),
        index=4,
        format_func=lambda k: CONTROLLER_LABELS[k],
    )

    arrivals = np.asarray(models_raw["arrivals"][scenario], dtype=np.int64)
    trace_a = rollout_trace(
        controllers[primary_key], TrafficIntersectionEnv(arrivals, scenario=scenario)
    )
    trace_b = rollout_trace(
        controllers[compare_key], TrafficIntersectionEnv(arrivals, scenario=scenario)
    )

    def summarize(trace: list[StepInfo]) -> dict[str, float]:
        q_sum = sum(s.total_queue for s in trace)
        served = sum(s.served for s in trace)
        overflow = sum(s.overflow for s in trace)
        end_q = trace[-1].total_queue
        return {
            "avg_wait": q_sum / max(served + end_q, 1),
            "peak_q": float(max(s.total_queue for s in trace)),
            "served": float(served),
            "overflow": float(overflow),
            "switches": float(sum(1 for s in trace if s.switched)),
        }

    sum_a = summarize(trace_a)
    sum_b = summarize(trace_b)
    delta_wait = 100.0 * (sum_b["avg_wait"] - sum_a["avg_wait"]) / max(sum_b["avg_wait"], 1e-6)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Agent A Avg Wait (15s steps/veh)",
        f"{sum_a['avg_wait']:.2f}",
        f"{delta_wait:+.1f}% lower vs B" if delta_wait >= 0 else f"{-delta_wait:.1f}% higher vs B",
    )
    m2.metric("Agent B Avg Wait (15s steps/veh)", f"{sum_b['avg_wait']:.2f}")
    m3.metric("Peak Queue (A vs B)", f"{int(sum_a['peak_q'])} vs {int(sum_b['peak_q'])}")
    m4.metric(
        "Overflow / Switches (A vs B)", f"{int(sum_a['overflow'])} / {int(sum_b['overflow'])}"
    )

    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    step_idx = ctrl_col1.slider("Tick (15s each, 0–239 = full real hour)", 0, 239, 90)
    play = ctrl_col2.button("Play 15-Minute Peak", width="stretch")

    slot_a, slot_b = st.columns(2)
    ph_a, ph_b = slot_a.empty(), slot_b.empty()

    if play:
        for idx in range(60, 120):
            ph_a.markdown(
                render_intersection_svg(
                    trace_a[idx], CONTROLLER_LABELS[primary_key], idx, len(trace_a)
                ),
                unsafe_allow_html=True,
            )
            ph_b.markdown(
                render_intersection_svg(
                    trace_b[idx], CONTROLLER_LABELS[compare_key], idx, len(trace_b)
                ),
                unsafe_allow_html=True,
            )
            time.sleep(0.10)
    else:
        ph_a.markdown(
            render_intersection_svg(
                trace_a[step_idx], CONTROLLER_LABELS[primary_key], step_idx, len(trace_a)
            ),
            unsafe_allow_html=True,
        )
        ph_b.markdown(
            render_intersection_svg(
                trace_b[step_idx], CONTROLLER_LABELS[compare_key], step_idx, len(trace_b)
            ),
            unsafe_allow_html=True,
        )

    queue_df = pd.DataFrame(
        {
            "Tick": np.arange(len(trace_a)),
            CONTROLLER_LABELS[primary_key]: [s.total_queue for s in trace_a],
            CONTROLLER_LABELS[compare_key]: [s.total_queue for s in trace_b],
        }
    ).set_index("Tick")
    st.markdown("**Total Waiting Queue Across Full Real Hour**")
    st.line_chart(queue_df, height=260)


def _render_linear_nonlinear_tab() -> None:
    st.subheader("Linear vs Nonlinear Classification Lab")
    st.caption(
        "Shows why a single-layer Perceptron fails on nonlinear data while CART Decision Tree "
        "and NumPy MLP (Backpropagation) succeed."
    )

    c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
    kind = c1.selectbox(
        "Benchmark Geometry",
        options=["linear", "xor", "circles"],
        index=1,
        format_func=lambda k: {
            "linear": "Linearly Separable",
            "xor": "Nonlinear XOR",
            "circles": "Nonlinear Concentric Circles",
        }[k],
    )
    noise = c2.slider("Noise Level", 0.05, 0.30, 0.14, 0.01)
    hidden = c3.slider("MLP Hidden Units (Layer 1)", 4, 32, 16, 4)

    split = make_synthetic_2d(kind=kind, n_samples=360, seed=42, noise=noise)
    p = Perceptron(learning_rate=0.05, max_epochs=45, seed=42).fit(split.X_train, split.y_train)
    t = DecisionTree(max_depth=5, min_samples_split=5).fit(split.X_train, split.y_train)
    m = MLP(
        hidden_dims=(hidden, max(4, hidden // 2)),
        activation="tanh",
        learning_rate=0.08,
        epochs=120,
        batch_size=64,
        seed=42,
    ).fit(split.X_train, split.y_train)

    x_min, x_max = split.X_train[:, 0].min() - 0.6, split.X_train[:, 0].max() + 0.6
    y_min, y_max = split.X_train[:, 1].min() - 0.6, split.X_train[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 140), np.linspace(y_min, y_max, 140))
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))
    cmap_bg = ListedColormap(["#DCEEFB", "#FDE2DC"])
    cmap_pts = ListedColormap(["#1B4F72", "#922B21"])
    for ax, (name, model) in zip(
        axes,
        [("Perceptron (Linear)", p), ("Decision Tree (CART)", t), ("MLP (Backprop)", m)],
        strict=True,
    ):
        zz = model.predict(grid).reshape(xx.shape)
        acc = model.score(split.X_test, split.y_test)
        ax.contourf(xx, yy, zz, cmap=cmap_bg, alpha=0.85)
        ax.scatter(
            split.X_test[:, 0],
            split.X_test[:, 1],
            c=split.y_test,
            cmap=cmap_pts,
            edgecolors="white",
            s=22,
        )
        ax.set_title(f"{name}\nTest Acc: {acc:.1%}", fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    lcol, rcol = st.columns(2)
    with lcol:
        st.markdown("**MLP Backpropagation Loss Curve**")
        st.line_chart(pd.DataFrame({"Cross-Entropy Loss": m.loss_history_}), height=200)
    with rcol:
        st.markdown("**Perceptron Misclassifications per Epoch**")
        st.line_chart(pd.DataFrame({"Errors": p.error_history_}), height=200)


def _render_dhaka_tab(metrics: dict[str, Any], models_raw: dict[str, Any]) -> None:
    ds = metrics["dataset"]
    st.subheader("Real 2026 Dhaka City Congestion Benchmarks (81 Corridors)")
    st.caption(
        f"{ds['source']} — {ds['date_start']} to {ds['date_end']} (CC BY 4.0). "
        "Features combine time, Bangladesh Fri/Sat weekend, NASA GPM rainfall, "
        "and Overture/OSM land-use."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Dhaka Corridors", f"{ds['raw_corridors']}")
    k2.metric("Valid 10-min Obs", f"{ds['total_valid_obs']:,}")
    k3.metric("Exogenous Features", f"{ds['n_features']}")
    k4.metric("Rainy Observations", f"{ds['rainy_share']:.1%}")

    if (PLOTS / "01_dhaka_2026_profiles.png").exists():
        st.image(str(PLOTS / "01_dhaka_2026_profiles.png"))

    st.markdown("### Held-Out Test Metrics (All Models From Scratch in NumPy)")
    rows = []
    for task_label, task_key in (
        ("Binary (Free-Flow vs Congested)", "dhaka_binary"),
        ("3-Class (MCI Low / Medium / High)", "dhaka_multiclass"),
    ):
        for m_key, m_name in (
            ("perceptron", "Perceptron (Linear)"),
            ("decision_tree", "Decision Tree (CART)"),
            ("mlp", "MLP (Backpropagation)"),
        ):
            res = metrics[task_key][m_key]
            rows.append(
                {
                    "Task": task_label,
                    "Model": m_name,
                    "Accuracy": f"{res['accuracy']:.1%}",
                    "Macro F1": f"{res['macro_f1']:.1%}",
                }
            )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if (PLOTS / "03_dhaka_training_and_benchmark.png").exists():
        st.image(str(PLOTS / "03_dhaka_training_and_benchmark.png"))

    left, right = st.columns(2)
    with left:
        st.markdown("**Decision Tree Top IF-THEN Rules (Binary Task)**")
        st.code("\n".join(metrics["dhaka_binary_tree_rules"]), language="text")
    with right:
        st.markdown("**Decision Tree Feature Importances (Gini Gain)**")
        imp_df = (
            pd.DataFrame(
                list(metrics["dhaka_binary_feature_importances"].items()),
                columns=["Feature", "Importance"],
            )
            .sort_values("Importance", ascending=False)
            .set_index("Feature")
        )
        st.bar_chart(imp_df, height=280)

    st.markdown("### Live Dhaka Corridor Congestion Predictor (81 Real Corridors)")
    corridors = list(models_raw["corridors"])
    default_idx = corridors.index("Mirpur_12") if "Mirpur_12" in corridors else 0
    p1, p2, p3, p4 = st.columns([1.4, 1.0, 1.0, 1.0])
    corridor = p1.selectbox(
        "Dhaka Corridor",
        options=corridors,
        index=default_idx,
        format_func=lambda c: c.replace("_", " "),
    )
    hour = p2.slider("Hour (0–23)", 0, 23, 18)
    dow = p3.selectbox(
        "Day of Week",
        options=list(range(7)),
        index=1,
        format_func=lambda d: [
            "Mon",
            "Tue",
            "Wed",
            "Thu",
            "Fri (wknd)",
            "Sat (wknd)",
            "Sun",
        ][d],
    )
    rain = p4.slider("NASA Rain (mm/h)", 0.0, 20.0, 0.0, 0.5)

    is_weekend = int(dow in (4, 5))
    is_rainy = int(rain > 0.0)
    static_feats = models_raw["corridors"][corridor]
    raw_vec = np.array(
        [
            float(hour),
            np.sin(2.0 * np.pi * hour / 24.0),
            np.cos(2.0 * np.pi * hour / 24.0),
            float(dow),
            float(is_weekend),
            float(rain),
            float(is_rainy),
            *static_feats,
        ],
        dtype=np.float64,
    )
    assert len(raw_vec) == len(REAL_FEATURE_COLUMNS)

    bundle = models_raw["dhaka_multiclass"]
    x_norm = ((raw_vec - np.asarray(bundle["mean"])) / np.asarray(bundle["std"]))[None, :]
    class_names = bundle["class_names"]
    pred_cols = st.columns(3)
    for col, (m_key, m_name, loader) in zip(
        pred_cols,
        [
            ("perceptron", "Perceptron", Perceptron.from_dict),
            ("decision_tree", "Decision Tree", DecisionTree.from_dict),
            ("mlp", "MLP (Backprop)", MLP.from_dict),
        ],
        strict=True,
    ):
        model = loader(bundle[m_key])
        pred_cls = int(model.predict(x_norm)[0])
        col.metric(m_name, class_names[pred_cls])


def _render_rl_tab(metrics: dict[str, Any], models_raw: dict[str, Any]) -> None:
    st.subheader("Q-Learning Policy, Q-Table Explorer & Real LibSignal Benchmark")

    if (PLOTS / "04_q_learning_and_libsignal_benchmark.png").exists():
        st.image(str(PLOTS / "04_q_learning_and_libsignal_benchmark.png"))

    st.markdown("### Real Intersection Evaluation (Exact Observed Vehicle Arrivals)")
    bench = metrics["rl_benchmarks"]
    table_rows = []
    for sc_key, sc_label in SCENARIO_LABELS.items():
        fx_wait = bench[sc_key]["fixed"]["avg_wait_mean"]
        for m_key, m_label in CONTROLLER_LABELS.items():
            s = bench[sc_key][m_key]
            gain = 100.0 * (fx_wait - s["avg_wait_mean"]) / max(fx_wait, 1e-6)
            table_rows.append(
                {
                    "Scenario": sc_label.split(" (")[0],
                    "Controller": m_label.split(" (")[0],
                    "Avg Wait (15s steps)": f"{s['avg_wait_mean']:.2f}",
                    "vs Fixed": f"{-gain:+.1f}%" if m_key != "fixed" else "baseline",
                    "Throughput": f"{int(s['throughput_mean'])}",
                    "Peak Q": f"{int(s['peak_queue_mean'])}",
                    "Overflow": f"{int(s['overflow_mean'])}",
                    "Switches": f"{int(s['switches_mean'])}",
                }
            )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.markdown("### Behavioral Cloning Accuracy vs Queue-Pressure Teacher")
    im_acc = metrics["controller_imitation_accuracy"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Perceptron vs Teacher", f"{im_acc['perceptron']:.1%}")
    c2.metric("Decision Tree vs Teacher", f"{im_acc['decision_tree']:.1%}")
    c3.metric("MLP (Backprop) vs Teacher", f"{im_acc['mlp']:.1%}")

    st.markdown("### Learned 50-State Q-Table")
    agent = QLearningAgent.from_dict(models_raw["q_agent"])
    q_rows = []
    for state_id in range(agent.n_states):
        ns_b, ew_b, phase = TrafficIntersectionEnv.decode_state(state_id)
        q_keep, q_switch = agent.q_table[state_id]
        q_rows.append(
            {
                "State ID": state_id,
                "NS Queue": BUCKET_LABELS[ns_b],
                "EW Queue": BUCKET_LABELS[ew_b],
                "Phase": "NS Green" if phase == 0 else "EW Green",
                "Q(Keep)": round(float(q_keep), 2),
                "Q(Switch)": round(float(q_switch), 2),
                "Best Action": "Switch" if q_switch > q_keep else "Keep",
                "Visits": int(agent.visit_counts[state_id].sum()),
            }
        )
    st.dataframe(pd.DataFrame(q_rows), width="stretch", hide_index=True, height=320)


def main() -> None:
    st.title("Smart Traffic Signal Control Agent")
    st.markdown(
        "**CSE 4111 — Artificial Intelligence Lab (Experiment 7: Machine Learning)**  \n"
        "From-scratch **Q-Learning**, **Decision Tree**, **Perceptron**, and **MLP "
        "(Backpropagation)** powered by **real Dhaka 2026** (81 corridors + NASA rain) "
        "and **LibSignal** camera/detector intersection flows."
    )

    if not (ARTIFACTS / "metrics.json").exists() or not (ARTIFACTS / "models.json").exists():
        st.error("Trained artifacts not found. Run `python -m src.train` first.")
        st.stop()

    metrics, models_raw = load_artifacts()
    controllers = build_controllers(models_raw)

    tabs = st.tabs(
        [
            "Live Intersection Replay",
            "Linear vs Nonlinear Lab",
            "Dhaka 2026 Benchmarks",
            "Q-Learning & Q-Table",
        ]
    )
    with tabs[0]:
        _render_live_tab(models_raw, controllers)
    with tabs[1]:
        _render_linear_nonlinear_tab()
    with tabs[2]:
        _render_dhaka_tab(metrics, models_raw)
    with tabs[3]:
        _render_rl_tab(metrics, models_raw)


if __name__ == "__main__":
    main()
