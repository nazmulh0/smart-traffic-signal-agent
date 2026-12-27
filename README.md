# Smart Traffic Signal Control Agent

> **CSE 4111 — Artificial Intelligence Lab | Experiment 7: Machine Learning**  
> **Department of Computer Science and Engineering, NITER (University of Dhaka)**  
> **Author:** Nazmul Hossain (`CS 2203060`)  
> **Live Interactive Web App:** [nazmulh0.github.io/smart-traffic-signal-agent](https://nazmulh0.github.io/smart-traffic-signal-agent/)

An intelligent learning agent that controls a simulated **4-way urban traffic intersection** using tabular **Q-Learning** (`State → Action → Reward → New State`), benchmarked against **from-scratch NumPy** implementations of **Decision Tree (CART)**, **Perceptron**, and **Multi-Layer Perceptron (Backpropagation)** — calibrated on the real-world **UCI 492 Metro Interstate Traffic Volume** dataset.

---

## Experiment 7 Syllabus Coverage

| Syllabus Requirement (PDF p. 7) | Implementation | Verification |
| :--- | :--- | :--- |
| **Decision Tree** | `src/models/decision_tree.py` — CART with Gini impurity, feature importances & IF-THEN rule export | `tests/test_models.py` |
| **Perceptron** | `src/models/perceptron.py` — Rosenblatt linear classifier (binary + OvR multiclass, pocket trick) | `tests/test_models.py` |
| **Linear vs Nonlinear classification** | `src/data.py` + `src/train.py` — Linear, XOR, Concentric Circles & bimodal real UCI rush-hour data | Plot `02` & App Tab 2 |
| **Multi-Layer Perceptron (MLP) + Backpropagation** | `src/models/mlp.py` — Forward pass, softmax cross-entropy, analytical chain-rule backprop, L2 & momentum | Finite-difference gradient check in `tests/test_models.py` |
| **Q-Learning (`State → Action → Reward → New State`)** | `src/rl/env.py` + `src/rl/q_learning.py` — 50-state tabular Q-Learning with min-green masking & decaying `α` | `tests/test_rl.py` |
| **Interactive Agent App** | `app.py` — 4-tab Streamlit dashboard with side-by-side SVG 4-way intersection simulation | `streamlit.testing.v1.AppTest` |

Zero external ML frameworks (`scikit-learn`, `PyTorch`, `TensorFlow`) are used — every learning algorithm is implemented directly in **NumPy**.

---

## Dataset Provenance

- **Primary Dataset:** [UCI ML Repository ID 492 — Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B) (`CC BY 4.0`, John Hogue, 2019).
- **Raw file:** `data/raw/Metro_Interstate_Traffic_Volume.csv.gz` (`48,204` rows, Oct 2012 – Sep 2018).
- **Cleaned unique hours:** `40,564` (removed duplicate timestamps, 10 `0 K` temperature glitches, and 1 `9,831.3 mm` rainfall glitch).
- **Volume stats:** Min `0` | Median `3,429` | Mean `3,291` | Max `7,280` veh/hr.
- **Honest scope note:** UCI 492 records highway hourly volume rather than per-lane Dhaka loop detectors. We use its **real rows** for supervised congestion classification and extract its **real empirical 24-hour weekday/weekend/wet-weather demand curves** to drive Poisson arrivals in the 4-way intersection simulation. Details in [`data/README.md`](data/README.md).

![Empirical 24-hour demand curves](artifacts/plots/01_hourly_demand_profiles.png)

---

## Key Measured Results

All numbers below are generated reproducibly by `python -m src.train` and saved in [`artifacts/metrics.json`](artifacts/metrics.json).

### 1. Linear vs Nonlinear 2D Benchmarks (Test Accuracy)

| Benchmark Geometry | Perceptron (Linear) | Decision Tree (CART) | MLP (Backpropagation) |
| :--- | :---: | :---: | :---: |
| Linearly Separable | **100.0%** | 97.0% | **100.0%** |
| Nonlinear XOR | 70.0% | 99.0% | **100.0%** |
| Nonlinear Concentric Circles | 58.0% | 98.0% | **100.0%** |

![Linear vs nonlinear decision boundaries](artifacts/plots/02_linear_vs_nonlinear_boundaries.png)

### 2. Real UCI 492 Congestion Classification (12,000 Stratified Sample, 20% Test)

| Task | Perceptron (Linear) | Decision Tree (CART) | MLP (Backpropagation) |
| :--- | :---: | :---: | :---: |
| Binary (`Free-Flow` vs `Congested`) | 85.2% (F1 85.1%) | 94.7% (F1 94.7%) | **95.0% (F1 95.0%)** |
| 3-Class (`Low` / `Medium` / `High`) | 70.9% (F1 70.6%) | 86.5% (F1 86.4%) | **89.0% (F1 89.0%)** |

![UCI 492 training curves and benchmark](artifacts/plots/03_uci_training_and_benchmark.png)

### 3. 4-Way Intersection Signal Control (30 Unseen Seeds per Scenario)

Metric: **Average Wait Time** (steps / vehicle, lower is better). Supervised controllers imitate a queue-pressure teacher (`Perceptron: 55.5%`, `Decision Tree: 100.0%`, `MLP: 99.8%` agreement — Perceptron collapses on the nonlinear `phase × (NS − EW)` decision boundary), whereas **Q-Learning trains autonomously from rewards alone**.

| Scenario | Fixed Timer | Perceptron | Decision Tree | MLP (Backprop) | Q-Learning (RL) | Q vs Fixed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Weekday Rush** | 7.11 ± 0.62 | 25.23 ± 1.40 | 3.05 ± 0.19 | 3.05 ± 0.19 | **3.15 ± 0.20** | **-55.7%** |
| **Weekday Normal** | 4.00 ± 0.12 | 30.99 ± 1.78 | 2.68 ± 0.13 | 2.69 ± 0.14 | **2.76 ± 0.12** | **-30.9%** |
| **Rainy Rush** *(unseen capacity drop)* | 10.07 ± 1.20 | 31.38 ± 1.76 | 6.59 ± 1.59 | 6.48 ± 1.58 | **5.81 ± 1.52** | **-42.3%** |
| **Weekend** | 3.62 ± 0.19 | 38.67 ± 2.29 | 2.22 ± 0.08 | 2.26 ± 0.10 | **2.38 ± 0.07** | **-34.4%** |

![Q-Learning policy and benchmark](artifacts/plots/04_q_learning_and_intersection_benchmark.png)

---

## Project Structure

```text
.
├── .github/workflows/ci.yml        # Automated Ruff lint/format + Pytest CI
├── app.py                          # Interactive 4-tab Streamlit dashboard
├── artifacts/
│   ├── metrics.json                # Reproducible benchmark results
│   ├── models.json                 # Serialized NumPy weights & Q-table
│   └── plots/                      # High-DPI report-ready Matplotlib plots
├── data/
│   ├── README.md                   # UCI 492 citation, schema & cleaning log
│   └── raw/Metro_Interstate_Traffic_Volume.csv.gz
├── src/
│   ├── data.py                     # Cleaning, cyclical features, splits & arrival curves
│   ├── train.py                    # End-to-end training, evaluation & plotting pipeline
│   ├── models/
│   │   ├── perceptron.py           # From-scratch Rosenblatt Perceptron
│   │   ├── decision_tree.py        # From-scratch CART Decision Tree (Gini)
│   │   └── mlp.py                  # From-scratch MLP with analytical backpropagation
│   └── rl/
│       ├── env.py                  # 4-way traffic intersection simulation environment
│       ├── q_learning.py           # Tabular Q-Learning agent with min-green masking
│       └── controllers.py          # Fixed timer, supervised cloning & evaluator
└── tests/
    ├── test_data.py
    ├── test_models.py              # Includes finite-difference backprop gradient check
    └── test_rl.py
```

---

## Run Locally

```bash
git clone https://github.com/nazmulh0/smart-traffic-signal-agent.git
cd smart-traffic-signal-agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest ruff

# Run tests and lint
ruff check . && ruff format --check . && pytest

# (Optional) Retrain everything and regenerate artifacts/
python -m src.train

# Launch the interactive dashboard
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Select repository `nazmulh0/smart-traffic-signal-agent`, branch `main`, main file `app.py`.
3. Click **Deploy** — trained models and plots load directly from `artifacts/` in under a second.
