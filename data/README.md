# Dataset Documentation

This project combines **two real-world, open, citable datasets** (`~1.08 MB` total compressed) so both the supervised congestion models and the reinforcement learning intersection controller run on authentic traffic measurements rather than synthetic curves.

---

## 1. Supervised Learning & Corridor Profiles — **Dhaka City Traffic 2026**
- **Title:** *Land Use and Hourly Traffic Congestion on Major Roads in Dhaka City: data and code*
- **Author:** Md Sabbir Islam (2026) — raw traffic records from Tabassum (2026)
- **DOI:** https://doi.org/10.5281/zenodo.25203661 (published 2026-12-14)
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`)
- **Files stored under `data/raw/dhaka_2026/`:**
  - `traffic_class_2026.csv.gz` (`135 KB`) — `8,640` 10-min timestamps × `81` real Dhaka corridors (Apr 7 – Jun 6, 2026), Google traffic classes `1` (Free-Flow) to `4` (Severe). `327` missing cells dropped during loading → **`699,513`** valid observations.
  - `traffic_mci_2026.csv.gz` (`746 KB`) — `8,640 × 81` continuous Google Mobility Congestion Index (`1.0` – `4.0`).
  - `dhaka_analysis_table_v4.csv` (`29 KB`) — `81` corridors × `25` land-use & OpenStreetMap network attributes (`0` nulls on all used exogenous columns).
  - `workday_hourly_profile.csv` (`35 KB`) — empirical 24-hour workday congestion curves per corridor.
  - `imerg_dhaka_30min.csv` (`79 KB`) — `2,926` real **NASA GPM IMERG** 30-min rainfall rows (`mm/h`) joined by `floor("30min")` timestamp.

### Exogenous Features Used (18 features — zero target leakage)
Target-derived aggregates in `dhaka_analysis_table_v4.csv` (such as `peak_mci`, `peak_excess`, `severe_pct`) are **excluded** from supervised inputs. Used features:
- Temporal (Bangladesh weekend = **Friday & Saturday**): `hour`, `hour_sin`, `hour_cos`, `day_of_week`, `is_weekend`
- Weather (NASA GPM IMERG): `rain_mmh`, `is_rainy`
- Land use & road network: `education_km2`, `market_km2`, `busstop_km2`, `building_km2`, `intersection_km2`, `road_rank`, `dist_centre_km`, `len_m`, `betweenness`, `ov_office_km2`, `ov_retail_km2`

### Supervised Targets
- **Binary (`Free-Flow` vs `Congested`):** official Google class `1` → `0`, `2/3/4` → `1` (`61.7%` / `38.3%`).
- **3-Class (`Low` / `Medium` / `High`):** continuous Google `MCI` tertiles (`< 1.08`, `1.08–1.619`, `>= 1.62`) for a balanced ~33/33/33 benchmark.

---

## 2. Q-Learning 4-Way Intersection RL — **`LibSignal` Real Camera/Detector Flows**
- **Repository:** https://github.com/DaRL-LibSignal/LibSignal (standard AAAI/NeurIPS/IJCAI traffic signal RL benchmark)
- **Files stored under `data/raw/libsignal/` (`54 KB` total):**
  - `hangzhou_07h.json.gz` — `1,848` real vehicles (07:00–08:00 AM, `hangzhou_1x1_bc-tyc_18041607_1h`)
  - `hangzhou_08h.json.gz` — `2,231` real vehicles (08:00–09:00 AM peak rush, `hangzhou_1x1_bc-tyc_18041608_1h`)
  - `hangzhou_10h.json.gz` — `2,021` real vehicles (10:00–11:00 AM, `hangzhou_1x1_bc-tyc_18041610_1h`)
  - `cologne1.json.gz` — `2,011` real vehicles (Cologne 1-intersection benchmark, SUMO/RESCO)

### 8-Lane Approach & Turning Movement Mapping
Each 1-hour real stream (`0–3599s`) is binned into **`240` ticks of `15` seconds** with shape **`(240, 8)`**:
`[N-Straight, N-Turn, S-Straight, S-Turn, E-Straight, E-Turn, W-Straight, W-Turn]`.

- **Hangzhou `1×1`** (CityFlow `road_x_y_d`, straight when `entry_dir == exit_dir`):
  - `road_1_2_3` → North, `road_1_0_1` → South, `road_2_1_2` → East, `road_0_1_0` → West
  - Straight vs Turn counts: `07h` (`1,574 / 274`), `08h` (`1,898 / 333`), `10h` (`1,719 / 302`)
- **Cologne 1** (4 major arms + minor slip road `130165204` merged into West):
  - `28198821#3` → North (`straight: 32038056#0`), `-32038056#3` → South (`straight: -28198821#4`), `23429231#1` → East (`straight: 32038051#0`), `27115123#2` + `130165204` → West (`straight: 32324544#0`)
  - Straight vs Turn counts: `913` straight / `1,098` turning (heavily turning European junction)

The simulator uses **4 non-conflicting protected phases** (`NS-Straight`, `NS-Turn`, `EW-Straight`, `EW-Turn`) rendered in **Bangladesh left-hand traffic (LHT)** orientation (vehicles drive on the left, with separate straight and protected-turn lanes).

### Honest Scope Note
- **Dhaka 2026** provides real congestion classes, urban land-use, and NASA rainfall — *not* per-lane vehicle trajectories.
- **LibSignal** provides real second-by-second per-lane turning vehicle arrivals — *not* Dhaka weather/land-use.
- Combining both keeps each task grounded in authentic measurements.
