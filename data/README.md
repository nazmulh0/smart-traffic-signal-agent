# Dataset Documentation

## Primary Real-World Dataset
- **Name:** Metro Interstate Traffic Volume (UCI ML Repository ID `492`)
- **File:** `data/raw/Metro_Interstate_Traffic_Volume.csv.gz` (396 KB, gzipped CSV)
- **Source:** https://archive.ics.uci.edu/ml/machine-learning-databases/00492/Metro_Interstate_Traffic_Volume.csv.gz
- **DOI:** https://doi.org/10.24432/C5X60B
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Citation:** Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B

## Raw Schema (48,204 rows, Oct 2012 – Sep 2018)
| Column | Type | Description |
| :--- | :--- | :--- |
| `holiday` | categorical | US national/regional holiday name or `"None"` |
| `temp` | float | Ambient temperature in Kelvin |
| `rain_1h` | float | Rain amount in mm over the past hour |
| `snow_1h` | float | Snow amount in mm over the past hour |
| `clouds_all` | int | Cloud cover percentage (0–100) |
| `weather_main` | categorical | Short weather category (`Clear`, `Clouds`, `Rain`, `Snow`, etc.) |
| `weather_description` | text | Detailed weather description |
| `date_time` | timestamp | Hourly measurement timestamp (CST) |
| `traffic_volume` | int | Hourly westbound I-94 vehicle count at ATR station 301 |

## Observed Raw Data Issues & Cleaning (`src/data.py`)
1. **Duplicate timestamps:** 48,204 rows represent 40,575 unique hours (multiple weather descriptions per hour). Deduplicated by `date_time` (`keep="first"`).
2. **Temperature glitches:** 10 rows record `temp == 0.0 K` (`-273.15 °C`); removed via `temp >= 200.0`.
3. **Rainfall glitch:** 1 row records `rain_1h == 9831.3 mm`; removed via `rain_1h <= 100.0`.
4. **String `"None"` in `holiday`:** Loaded with `keep_default_na=False` so `"None"` is never coerced unpredictably to `NaN`.

## How This Dataset Is Used (Honest Provenance)
1. **Supervised Learning (Experiment 7):** Real hourly records are labeled into binary (`Congested >= 3,400` vs `Free-Flow < 3,400`) and 3-class (`Low < 2,200`, `Medium 2,200–4,599`, `High >= 4,600`) congestion targets to benchmark our from-scratch **Decision Tree**, **Perceptron**, and **MLP (Backpropagation)** models. Because traffic peaks bimodally (morning & evening rush hours), the feature space is genuinely nonlinear.
2. **Q-Learning Intersection Calibration:** This dataset measures highway volume rather than per-lane 4-way Dhaka loop detectors. We extract its **real empirical 24-hour weekday/weekend/wet-weather demand curves** and scale them to realistic per-step vehicle arrival probabilities inside the simulated 4-way urban intersection (`src/rl/env.py`).
