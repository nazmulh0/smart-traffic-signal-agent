# Smart Traffic Signal Control Agent

> **CSE 4111 — Artificial Intelligence Lab | Experiment 7: Machine Learning**  
> **Department of Computer Science and Engineering, NITER (University of Dhaka)**  
> **Author:** Nazmul Hossain (`CS 2203060`)  
> **Live Interactive Web App:** [nazmulh0.github.io/smart-traffic-signal-agent](https://nazmulh0.github.io/smart-traffic-signal-agent/)

An intelligent learning agent that optimizes a **4-way urban traffic intersection** using tabular **Q-Learning** (`State → Action → Reward → New State`), benchmarked against **from-scratch NumPy** implementations of **Decision Tree (CART)**, **Perceptron**, and **Multi-Layer Perceptron (Backpropagation)** — powered by two real-world datasets: **Dhaka City Traffic 2026** (`81` corridors + NASA GPM rainfall) and **`LibSignal`** (`Hangzhou 1×1` & `Cologne 1` camera/detector vehicle arrival streams).

---

## Experiment 7 Syllabus Coverage

| Syllabus Requirement (PDF p. 7) | Implementation | Verification |
| :--- | :--- | :--- |
| **Decision Tree** | `src/models/decision_tree.py` — CART with Gini impurity, feature importances & IF-THEN rules | `tests/test_models.py` |
| **Perceptron** | `src/models/perceptron.py` — Rosenblatt linear classifier (binary + OvR multiclass, pocket trick) | `tests/test_models.py` |
| **Linear vs Nonlinear classification** | `src/data.py` + `src/train.py` — Linear, XOR, Circles & real nonlinear Dhaka 2026 traffic | Plot `02` & App Tab 2 |
| **Multi-Layer Perceptron (MLP) + Backpropagation** | `src/models/mlp.py` — Softmax cross-entropy, analytical chain-rule backprop, L2 & momentum | Finite-difference gradient check in `tests/test_models.py` |
| **Q-Learning (`State → Action → Reward → New State`)** | `src/rl/env.py` + `src/rl/q_learning.py` — 50-state tabular Q-Learning with min-green masking & decaying `α` | Generalizes to unseen `hangzhou_10h` (`tests/test_rl.py`) |
| **Interactive Agent Apps** | `docs/` (live GitHub Pages 60fps Canvas app) + `app.py` (4-tab Streamlit app) | `AppTest` + JS↔Python parity |

Zero external ML frameworks (`scikit-learn`, `PyTorch`, `TensorFlow`) are used — every learning algorithm is implemented directly in **NumPy**.

---

## Real-World Datasets (`~1.08 MB` compressed)

1. **Supervised ML & Dhaka Corridor Profiles — [Dhaka City Traffic 2026](https://doi.org/10.5281/zenodo.25203661)** (`CC BY 4.0`, Md Sabbir Islam, 2026):
   - `8,640` 10-min timestamps × `81` real Dhaka corridors (`Abdullahpur`, `Airport`, `Mirpur_12`, `Kuril_Bishwaroad`, `Uttara`, ..., `Postogola`), Apr 7 – Jun 6, 2026 → **`699,513`** valid observations.
   - Joined with Overture/OpenStreetMap land-use & road-network attributes + **`2,926`** real **NASA GPM IMERG** 30-min rainfall records (`22.4%` rainy observations).
   - **18 pure exogenous features** (target-derived columns excluded; Bangladesh weekend = **Friday & Saturday**).
2. **Q-Learning 4-Way Intersection Flows — [`DaRL-LibSignal/LibSignal`](https://github.com/DaRL-LibSignal/LibSignal):**
   - `hangzhou_07h` (`1,848` real vehicles), `hangzhou_08h` (`2,231` real peak vehicles), `hangzhou_10h` (`2,021` real vehicles — **held out, unseen during training**), and `cologne1` (`2,011` real vehicles).
   - Exact arrival timestamps binned into **`240` ticks × `15` seconds** per real hour. Details in [`data/README.md`](data/README.md).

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

Because Dhaka congestion depends nonlinearly on time, corridor location, land-use density, and rainfall, the linear **Perceptron** collapses while **CART Decision Tree** and **MLP (Backpropagation)** outperform it by **~19–21 percentage points**.

| Task | Perceptron (Linear) | Decision Tree (CART) | MLP (Backpropagation) |
| :--- | :---: | :---: | :---: |
| Binary (`Free-Flow` vs `Congested`) | 60.3% (F1 56.9%) | 79.0% (F1 77.8%) | **81.7% (F1 80.7%)** |
| 3-Class (`MCI` Tiers: `Low` / `Medium` / `High`) | 51.2% (F1 46.4%) | 67.3% (F1 66.8%) | **70.0% (F1 69.6%)** |

![Dhaka 2026 training curves and benchmark](artifacts/plots/03_dhaka_training_and_benchmark.png)

### 3. Real `LibSignal` 4-Way Intersection Control (Exact Observed Vehicle Arrivals)

Metric: **Average Wait Time** (`15s` steps / vehicle, lower is better). Supervised controllers imitate a queue-pressure teacher (`Perceptron: 69.3%`, `Decision Tree: 99.9%`, `MLP: 99.5%`). **Q-Learning** trains autonomously from rewards by rotating across `hangzhou_07h`, `hangzhou_08h`, and `cologne1` — and **`hangzhou_10h` is completely unseen**.

| Real Intersection Flow | Fixed Timer | Perceptron | Decision Tree | MLP (Backprop) | Q-Learning (RL) | Q vs Fixed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hangzhou 07:00** (`1,848` veh) | 5.00 | 9.86 | **3.04** | **3.04** | 3.06 | **-38.8%** |
| **Hangzhou 08:00** (`2,231` veh, Peak) | 5.71 | 9.28 | 4.91 | 5.26 | **4.55** | **-20.4% (#1)** |
| **Hangzhou 10:00** (`2,021` veh, **Unseen**) | 4.22 | 10.78 | **2.92** | **2.92** | 3.05 | **-27.7%** |
| **Cologne 1** (`2,011` veh) | 5.91 | 11.40 | 6.41 | 6.41 | **5.52** | **-6.7% (#1)** |

![Q-Learning policy and LibSignal benchmark](artifacts/plots/04_q_learning_and_libsignal_benchmark.png)

---

## Project Structure

```text
.
├── .github/workflows/ci.yml        # Automated Ruff lint/format + Pytest CI
├── Dockerfile                      # Containerized Streamlit deployment
├── app.py                          # Interactive 4-tab Streamlit dashboard
├── docs/                           # Live GitHub Pages 60fps Canvas web app
├── artifacts/
│   ├── metrics.json                # Reproducible benchmark results
│   ├── models.json                 # Exported NumPy weights, Q-table, corridors & arrivals
│   └── plots/                      # High-DPI report-ready Matplotlib plots
├── data/
│   ├── README.md                   # Exact citations, licenses & approach mapping
│   └── raw/
│       ├── dhaka_2026/             # 81 Dhaka corridors + NASA GPM IMERG rainfall
│       └── libsignal/              # Hangzhou 07/08/10h & Cologne 1 real flows
├── src/
│   ├── data.py                     # Dhaka panel join, splits & LibSignal binning
│   ├── train.py                    # End-to-end training, evaluation & plotting pipeline
│   ├── models/                     # From-scratch Perceptron, CART Decision Tree & MLP
│   └── rl/                         # LibSignal intersection env, Q-Learning & baselines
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
