# Smart Traffic Signal Control Agent

> **Live Demo:** [nazmulh0.github.io/smart-traffic-signal-agent](https://nazmulh0.github.io/smart-traffic-signal-agent/)  
> **Author:** Nazmul Hossain (`@nazmulh0`)

An intelligent **4-phase, 8-lane traffic signal controller** using tabular **Q-Learning** with **Bangladesh left-hand traffic (LHT)** orientation and **protected straight/turning phases**, benchmarked against **from-scratch NumPy** implementations of **CART Decision Tree**, **Perceptron**, and **Multi-Layer Perceptron (Backpropagation)** — powered by two real-world datasets: **Dhaka City Traffic 2026** (`81` corridors + NASA GPM rainfall) and **`LibSignal`** (`Hangzhou 1×1` & `Cologne 1` real straight + turning vehicle streams).

---

## Core Architecture & Algorithms

| Component | Implementation | Verification |
| :--- | :--- | :--- |
| **Decision Tree** | `src/models/decision_tree.py` — CART with Gini impurity, feature importances & IF-THEN rules | `tests/test_models.py` |
| **Perceptron** | `src/models/perceptron.py` — Rosenblatt linear classifier (binary + OvR multiclass, pocket trick) | `tests/test_models.py` |
| **Linear vs Nonlinear Analysis** | `src/data.py` + `src/train.py` — Linear, XOR, Circles & real nonlinear Dhaka 2026 traffic | Plot `02` & App Tab 2 |
| **Multi-Layer Perceptron (MLP)** | `src/models/mlp.py` — Softmax cross-entropy, analytical backpropagation, L2 & momentum | Finite-difference gradient check in `tests/test_models.py` |
| **4-Phase Q-Learning Agent** | `src/rl/env.py` + `src/rl/q_learning.py` — 96 rank-gap states, 4 protected phases (`NS-Straight`, `NS-Turn`, `EW-Straight`, `EW-Turn`), min-green masking & decaying `α` | Generalizes to unseen `hangzhou_10h` (`tests/test_rl.py`) |
| **Interactive LHT Dashboards** | `docs/` (live GitHub Pages 60fps Canvas with curved turning cars) + `app.py` (4-tab Streamlit app) | `AppTest` + JS↔Python parity |

Zero external ML frameworks (`scikit-learn`, `PyTorch`, `TensorFlow`) are used — every learning algorithm is implemented directly in **NumPy**.

---

## Real-World Datasets (`~1.08 MB` compressed)

1. **Supervised Congestion Modeling — [Dhaka City Traffic 2026](https://doi.org/10.5281/zenodo.25203661)** (`CC BY 4.0`, Md Sabbir Islam, 2026):
   - `8,640` 10-min timestamps × `81` real Dhaka corridors (`Abdullahpur`, `Airport`, `Mirpur_12`, `Kuril_Bishwaroad`, `Uttara`, ..., `Postogola`), Apr 7 – Jun 6, 2026 → **`699,513`** valid observations.
   - Joined with Overture/OpenStreetMap land-use & road-network attributes + **`2,926`** real **NASA GPM IMERG** 30-min rainfall records (`22.4%` rainy observations).
   - **18 pure exogenous features** (target-derived columns excluded; Bangladesh weekend = **Friday & Saturday**).
2. **4-Phase Intersection RL — [`DaRL-LibSignal/LibSignal`](https://github.com/DaRL-LibSignal/LibSignal):**
   - Exact straight vs turning routes split into `(240, 8)` ticks (`[N-S, N-T, S-S, S-T, E-S, E-T, W-S, W-T]` at `15s/tick`):
     - `hangzhou_07h`: `1,848` veh (`274` turning)
     - `hangzhou_08h`: `2,231` veh (`333` turning)
     - `hangzhou_10h`: `2,021` veh (`302` turning — **held out, unseen during training**)
     - `cologne1`: `2,011` veh (`1,098` turning)
   - Details and exact road-edge mappings in [`data/README.md`](data/README.md).

![Real 2026 Dhaka workday congestion profiles](artifacts/plots/01_dhaka_2026_profiles.png)

---

## Key Measured Results

All metrics are generated reproducibly by `python -m src.train` and saved in [`artifacts/metrics.json`](artifacts/metrics.json).

### 1. Linear vs Nonlinear 2D Benchmarks (Test Accuracy)

| Geometry | Perceptron (Linear) | Decision Tree (CART) | MLP (Backpropagation) |
| :--- | :---: | :---: | :---: |
| Linearly Separable | **100.0%** | 97.0% | **100.0%** |
| Nonlinear XOR | 70.0% | 99.0% | **100.0%** |
| Nonlinear Concentric Circles | 58.0% | 98.0% | **100.0%** |

![Linear vs nonlinear decision boundaries](artifacts/plots/02_linear_vs_nonlinear_boundaries.png)

### 2. Real Dhaka 2026 Congestion Classification (15,000 Stratified Sample, 20% Test)

Because Dhaka congestion depends nonlinearly on time, corridor location, land-use density, and rainfall, the linear **Perceptron** falls ~19–21 percentage points behind **CART Decision Tree** and **MLP (Backpropagation)**.

| Task | Perceptron (Linear) | Decision Tree (CART) | MLP (Backpropagation) |
| :--- | :---: | :---: | :---: |
| Binary (`Free-Flow` vs `Congested`) | 60.3% (F1 56.9%) | 79.0% (F1 77.8%) | **81.7% (F1 80.7%)** |
| 3-Class (`MCI` Tiers: `Low` / `Medium` / `High`) | 51.2% (F1 46.4%) | 67.3% (F1 66.8%) | **70.0% (F1 69.6%)** |

![Dhaka 2026 training curves and benchmark](artifacts/plots/03_dhaka_training_and_benchmark.png)

### 3. 4-Phase Protected-Turn Control on Real `LibSignal` Flows (8 Straight + Turning Lanes)

Metric: **Average Wait Time** (`15s` steps / vehicle, lower is better). Fixed 4-phase baseline cycles `NS-Straight (5), NS-Turn (2), EW-Straight (5), EW-Turn (2)`. Supervised controllers imitate a max-pressure teacher (`Perceptron: 44.4%`, `Decision Tree: 92.3%`, `MLP: 99.1%`). **Q-Learning** trains autonomously from delayed rewards across `96` rank-gap states (`phase`, `dominant_phase`, `empty`, `gap_bucket`) with **`hangzhou_10h` completely unseen**.

| Real Intersection Flow | Fixed 4-Phase | Perceptron | Decision Tree | MLP (Backprop) | Q-Learning (RL) | Q vs Fixed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hangzhou 07:00** (`1,848` veh, `274` turn) | 6.60 | 23.14 | 4.82 | **4.42** | 4.51 | **-31.6%** |
| **Hangzhou 08:00** (`2,231` veh, `333` turn) | 7.01 | 20.43 | 5.26 | **5.01** | 5.07 | **-27.7%** |
| **Hangzhou 10:00** (`2,021` veh, **Unseen**) | 6.40 | 18.09 | 4.62 | 4.36 | **4.31** | **-32.7% (#1)** |
| **Cologne 1** (`2,011` veh, `1,098` turn) | 11.87 | 59.40 | 8.53 | **7.95** | 9.01 | **-24.1%** |

![4-phase Q-Learning policy and LibSignal benchmark](artifacts/plots/04_q_learning_and_libsignal_benchmark.png)

---

## Project Structure

```text
.
├── .github/workflows/ci.yml        # Automated Ruff lint/format + Pytest CI
├── Dockerfile                      # Containerized Streamlit deployment
├── app.py                          # 4-tab Streamlit dashboard (LHT 4-phase SVG)
├── docs/                           # Live GitHub Pages 60fps Canvas app (LHT curved turns)
├── artifacts/
│   ├── metrics.json                # Reproducible benchmark results
│   ├── models.json                 # Exported NumPy weights, Q-table, corridors & 8-lane flows
│   └── plots/                      # High-DPI Matplotlib plots
├── data/
│   ├── README.md                   # Citations, licenses & exact turning-lane mappings
│   └── raw/
│       ├── dhaka_2026/             # 81 Dhaka corridors + NASA GPM IMERG rainfall
│       └── libsignal/              # Hangzhou 07/08/10h & Cologne 1 real flows
├── src/
│   ├── data.py                     # Dhaka panel join, splits & 8-lane turning parser
│   ├── train.py                    # End-to-end training, evaluation & plotting pipeline
│   ├── models/                     # From-scratch Perceptron, CART Decision Tree & MLP
│   └── rl/                         # 4-phase 8-lane env, 96-state Q-Learning & baselines
└── tests/                          # Data, backprop gradient-check & RL generalization tests
```

---

## Run Locally

```bash
git clone https://github.com/nazmulh0/smart-traffic-signal-agent.git
cd smart-traffic-signal-agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest ruff

# Lint & test
ruff check . && ruff format --check . && pytest

# (Optional) Retrain everything and regenerate artifacts/
python -m src.train

# Launch Streamlit dashboard
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → select `nazmulh0/smart-traffic-signal-agent`, branch `main`, main file `app.py`, Python `3.11` → **Deploy**.
