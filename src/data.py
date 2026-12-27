"""Real Dhaka 2026 spatiotemporal dataset and LibSignal intersection arrival loaders."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DHAKA_DIR = PROJECT_ROOT / "data" / "raw" / "dhaka_2026"
LIBSIGNAL_DIR = PROJECT_ROOT / "data" / "raw" / "libsignal"

MCI_LOW_MED = 1.08
MCI_MED_HIGH = 1.62

REAL_FEATURE_COLUMNS = [
    "hour",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "rain_mmh",
    "is_rainy",
    "education_km2",
    "market_km2",
    "busstop_km2",
    "building_km2",
    "intersection_km2",
    "road_rank",
    "dist_centre_km",
    "len_m",
    "betweenness",
    "ov_office_km2",
    "ov_retail_km2",
]

# Static exogenous corridor attributes (excludes target-derived columns like peak_mci/severe_pct).
CORRIDOR_FEATURE_COLUMNS = [
    "education_km2",
    "market_km2",
    "busstop_km2",
    "building_km2",
    "intersection_km2",
    "road_rank",
    "dist_centre_km",
    "len_m",
    "betweenness",
    "ov_office_km2",
    "ov_retail_km2",
]

# Exact CityFlow / SUMO entry-road -> [N, S, E, W] approach index mapping.
ENTRY_ROAD_MAP: dict[str, dict[str, int]] = {
    "hangzhou_07h": {"road_1_2_3": 0, "road_1_0_1": 1, "road_2_1_2": 2, "road_0_1_0": 3},
    "hangzhou_08h": {"road_1_2_3": 0, "road_1_0_1": 1, "road_2_1_2": 2, "road_0_1_0": 3},
    "hangzhou_10h": {"road_1_2_3": 0, "road_1_0_1": 1, "road_2_1_2": 2, "road_0_1_0": 3},
    # Cologne 1 has 4 major approaches plus a minor slip road (130165204) merged into West.
    "cologne1": {
        "28198821#3": 0,
        "-32038056#3": 1,
        "23429231#1": 2,
        "27115123#2": 3,
        "130165204": 3,
    },
}

# Exact opposite exit edge for each Cologne 1 approach to separate straight vs turning flows.
COLOGNE1_STRAIGHT_EXIT: dict[int, str] = {
    0: "32038056#0",  # North -> South
    1: "-28198821#4",  # South -> North
    2: "32038051#0",  # East -> West
    3: "32324544#0",  # West -> East
}

LANE_NAMES_8 = (
    "N-Straight",
    "N-Turn",
    "S-Straight",
    "S-Turn",
    "E-Straight",
    "E-Turn",
    "W-Straight",
    "W-Turn",
)

LIBSIGNAL_SCENARIOS = ("hangzhou_07h", "hangzhou_08h", "hangzhou_10h", "cologne1")


@dataclass(frozen=True)
class DatasetSplit:
    """Standardized train/test split with train-only normalization statistics."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray


def load_dhaka_metadata(dhaka_dir: Path = DHAKA_DIR) -> pd.DataFrame:
    """Load the 81 Dhaka corridor urban land-use and OpenStreetMap attributes."""
    path = dhaka_dir / "dhaka_analysis_table_v4.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing Dhaka metadata at {path}")
    return pd.read_csv(path)


def load_dhaka_hourly_profiles(dhaka_dir: Path = DHAKA_DIR) -> dict[str, list[float]]:
    """Load empirical 24-hour workday congestion curves for all 81 Dhaka corridors."""
    df = pd.read_csv(dhaka_dir / "workday_hourly_profile.csv")
    return {col: df[col].astype(float).tolist() for col in df.columns if col != "hour"}


def load_dhaka_panel(
    dhaka_dir: Path = DHAKA_DIR, max_samples: int | None = 30000, seed: int = 42
) -> pd.DataFrame:
    """Load long-format Dhaka 2026 spatiotemporal records joined with land-use and NASA rain."""
    cls_df = pd.read_csv(dhaka_dir / "traffic_class_2026.csv.gz")
    mci_df = pd.read_csv(dhaka_dir / "traffic_mci_2026.csv.gz")
    rain_df = pd.read_csv(dhaka_dir / "imerg_dhaka_30min.csv")
    meta_df = load_dhaka_metadata(dhaka_dir)

    corridors = [c for c in cls_df.columns if c not in ("timestamp", "time", "day")]
    ts = pd.to_datetime(cls_df["timestamp"], format="%Y%m%d_%H%M%S")
    rain_df["time_local"] = pd.to_datetime(rain_df["time_local"])
    rain_map = dict(zip(rain_df["time_local"], rain_df["rain_mmh"].astype(float), strict=True))

    ts_30min = ts.dt.floor("30min")
    rain_vals = ts_30min.map(rain_map).fillna(0.0).to_numpy(dtype=np.float64)
    hours = ts.dt.hour.to_numpy(dtype=np.int64)
    dows = ts.dt.dayofweek.to_numpy(dtype=np.int64)
    # Bangladesh weekend is Friday (4) and Saturday (5).
    weekends = np.isin(dows, (4, 5)).astype(np.int64)

    cls_mat = cls_df[corridors].to_numpy(dtype=np.float64)
    mci_mat = mci_df[corridors].to_numpy(dtype=np.float64)
    valid_pairs = np.argwhere(~np.isnan(cls_mat) & ~np.isnan(mci_mat))

    if max_samples is not None and max_samples < len(valid_pairs):
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(valid_pairs), size=max_samples, replace=False)
        valid_pairs = valid_pairs[chosen]

    row_idx = valid_pairs[:, 0]
    col_idx = valid_pairs[:, 1]

    meta_indexed = meta_df.set_index("location").loc[corridors]
    meta_mat = meta_indexed[CORRIDOR_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    selected_meta = meta_mat[col_idx]

    panel = pd.DataFrame(selected_meta, columns=CORRIDOR_FEATURE_COLUMNS)
    panel["location"] = np.asarray(corridors)[col_idx]
    panel["date_time"] = ts.to_numpy()[row_idx]
    panel["hour"] = hours[row_idx]
    panel["hour_sin"] = np.sin(2.0 * np.pi * panel["hour"] / 24.0)
    panel["hour_cos"] = np.cos(2.0 * np.pi * panel["hour"] / 24.0)
    panel["day_of_week"] = dows[row_idx]
    panel["is_weekend"] = weekends[row_idx]
    panel["rain_mmh"] = rain_vals[row_idx]
    panel["is_rainy"] = (panel["rain_mmh"] > 0.0).astype(int)
    panel["traffic_class"] = cls_mat[row_idx, col_idx].astype(int)
    panel["mci"] = mci_mat[row_idx, col_idx].astype(np.float64)

    panel["congestion_binary"] = (panel["traffic_class"] >= 2).astype(int)
    panel["congestion_level"] = np.where(
        panel["mci"] < MCI_LOW_MED,
        0,
        np.where(panel["mci"] < MCI_MED_HIGH, 1, 2),
    ).astype(int)
    return panel


def stratified_split_indices(
    y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic stratified train and test index arrays."""
    if not 0.0 < test_ratio < 1.0:
        raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")

    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        rng.shuffle(cls_idx)
        n_test = max(1, int(round(len(cls_idx) * test_ratio)))
        test_parts.append(cls_idx[:n_test])
        train_parts.append(cls_idx[n_test:])

    train_idx = np.concatenate(train_parts)
    test_idx = np.concatenate(test_parts)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def prepare_supervised_dataset(
    df: pd.DataFrame,
    task: str = "binary",
    feature_columns: list[str] | None = None,
    test_ratio: float = 0.2,
    max_samples: int | None = None,
    seed: int = 42,
) -> DatasetSplit:
    """Build a leakage-free standardized split for Dhaka congestion classification."""
    if task == "binary":
        target_col = "congestion_binary"
        class_names = ("Free-Flow", "Congested")
    elif task == "multiclass":
        target_col = "congestion_level"
        class_names = ("Low", "Medium", "High")
    else:
        raise ValueError(f"Unknown task '{task}'. Expected 'binary' or 'multiclass'.")

    cols = list(feature_columns) if feature_columns is not None else list(REAL_FEATURE_COLUMNS)
    X_all = df[cols].to_numpy(dtype=np.float64)
    y_all = df[target_col].to_numpy(dtype=np.int64)

    if max_samples is not None and max_samples < len(y_all):
        rng = np.random.default_rng(seed)
        chosen: list[np.ndarray] = []
        for cls in np.unique(y_all):
            cls_idx = np.flatnonzero(y_all == cls)
            k = max(1, int(round(max_samples * len(cls_idx) / len(y_all))))
            chosen.append(rng.choice(cls_idx, size=min(k, len(cls_idx)), replace=False))
        subset = np.concatenate(chosen)
        X_all = X_all[subset]
        y_all = y_all[subset]

    train_idx, test_idx = stratified_split_indices(y_all, test_ratio=test_ratio, seed=seed)
    X_train_raw, y_train = X_all[train_idx], y_all[train_idx]
    X_test_raw, y_test = X_all[test_idx], y_all[test_idx]

    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)

    return DatasetSplit(
        X_train=(X_train_raw - mean) / std,
        y_train=y_train,
        X_test=(X_test_raw - mean) / std,
        y_test=y_test,
        feature_names=tuple(cols),
        class_names=class_names,
        mean=mean,
        std=std,
    )


def _is_straight_movement(scenario: str, approach: int, route: list[str]) -> bool:
    if len(route) < 2:
        return True
    if scenario == "cologne1":
        return route[-1] == COLOGNE1_STRAIGHT_EXIT[approach]
    # In CityFlow Hangzhou grids (road_x_y_d), the trailing direction digit matches when straight.
    return route[0].split("_")[-1] == route[-1].split("_")[-1]


def load_libsignal_arrivals(
    scenario: str, bin_seconds: int = 15, horizon_seconds: int = 3600
) -> np.ndarray:
    """Convert real LibSignal vehicle trips into (T, 8) [N-S, N-T, S-S, S-T, E-S, E-T, W-S, W-T]."""
    if scenario not in ENTRY_ROAD_MAP:
        raise ValueError(f"Unknown LibSignal scenario '{scenario}'. Expected {LIBSIGNAL_SCENARIOS}")
    path = LIBSIGNAL_DIR / f"{scenario}.json.gz"
    if not path.exists():
        raise FileNotFoundError(f"Missing LibSignal flow file at {path}")

    n_steps = horizon_seconds // bin_seconds
    arrivals = np.zeros((n_steps, 8), dtype=np.int64)
    road_map = ENTRY_ROAD_MAP[scenario]

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        records = json.load(fh)

    for rec in records:
        start_t = int(rec["startTime"])
        if 0 <= start_t < horizon_seconds:
            route = rec["route"]
            approach = road_map[route[0]]
            is_straight = _is_straight_movement(scenario, approach, route)
            lane_idx = approach * 2 + (0 if is_straight else 1)
            arrivals[start_t // bin_seconds, lane_idx] += 1

    return arrivals


def make_synthetic_2d(
    kind: str = "xor", n_samples: int = 400, seed: int = 42, noise: float = 0.16
) -> DatasetSplit:
    """Create canonical 2D linear vs nonlinear classification benchmarks."""
    rng = np.random.default_rng(seed)
    if kind == "linear":
        X = rng.normal(0.0, 1.0, size=(n_samples, 2))
        margin = X[:, 0] + 0.8 * X[:, 1]
        y = (margin > 0.0).astype(np.int64)
        X[:, 0] += np.where(margin > 0, 0.45, -0.45)
        X[:, 1] += np.where(margin > 0, 0.35, -0.35)
    elif kind == "xor":
        half = n_samples // 4
        centers = [(-1.0, -1.0, 0), (1.0, 1.0, 0), (-1.0, 1.0, 1), (1.0, -1.0, 1)]
        xs, ys = [], []
        for idx, (cx, cy, label) in enumerate(centers):
            count = half if idx < 3 else n_samples - 3 * half
            xs.append(rng.normal(loc=(cx, cy), scale=max(noise * 2.2, 0.15), size=(count, 2)))
            ys.append(np.full(count, label, dtype=np.int64))
        X = np.vstack(xs)
        y = np.concatenate(ys)
    elif kind == "circles":
        half = n_samples // 2
        angles_in = rng.uniform(0, 2 * np.pi, size=half)
        radii_in = rng.normal(0.65, noise * 0.6, size=half)
        angles_out = rng.uniform(0, 2 * np.pi, size=n_samples - half)
        radii_out = rng.normal(1.55, noise * 0.6, size=n_samples - half)
        X = np.vstack(
            [
                np.column_stack([radii_in * np.cos(angles_in), radii_in * np.sin(angles_in)]),
                np.column_stack([radii_out * np.cos(angles_out), radii_out * np.sin(angles_out)]),
            ]
        )
        y = np.concatenate(
            [np.zeros(half, dtype=np.int64), np.ones(n_samples - half, dtype=np.int64)]
        )
    else:
        raise ValueError(
            f"Unknown synthetic kind '{kind}'. Expected 'linear', 'xor', or 'circles'."
        )

    train_idx, test_idx = stratified_split_indices(y, test_ratio=0.25, seed=seed)
    X_train_raw, y_train = X[train_idx], y[train_idx]
    X_test_raw, y_test = X[test_idx], y[test_idx]
    mean = X_train_raw.mean(axis=0)
    std = np.where(X_train_raw.std(axis=0) < 1e-8, 1.0, X_train_raw.std(axis=0))

    return DatasetSplit(
        X_train=(X_train_raw - mean) / std,
        y_train=y_train,
        X_test=(X_test_raw - mean) / std,
        y_test=y_test,
        feature_names=("x1", "x2"),
        class_names=("Class 0", "Class 1"),
        mean=mean,
        std=std,
    )
