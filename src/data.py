"""Dataset loading, cleaning, feature engineering, and arrival-profile extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv.gz"

BINARY_THRESHOLD = 3400
LOW_MEDIUM_THRESHOLD = 2200
MEDIUM_HIGH_THRESHOLD = 4600

REAL_FEATURE_COLUMNS = [
    "hour",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "temp_c",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "is_wet",
]

BOUNDARY_2D_FEATURES = ["hour", "day_of_week"]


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


def load_raw_traffic(path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the raw UCI 492 Metro Interstate Traffic Volume CSV (gzipped or plain)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See data/README.md for the UCI 492 download URL."
        )
    return pd.read_csv(path, keep_default_na=False)


def clean_traffic(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate timestamps, drop sensor glitches, and engineer traffic features."""
    cleaned = df.copy()
    cleaned["date_time"] = pd.to_datetime(cleaned["date_time"])
    cleaned = cleaned.sort_values("date_time").drop_duplicates(subset=["date_time"], keep="first")

    # Drop physically impossible sensor glitches observed in UCI 492 (0 K temp, 9831 mm rain).
    valid_mask = (cleaned["temp"] >= 200.0) & (cleaned["rain_1h"] <= 100.0)
    cleaned = cleaned.loc[valid_mask].reset_index(drop=True)

    cleaned["temp_c"] = cleaned["temp"] - 273.15
    cleaned["hour"] = cleaned["date_time"].dt.hour.astype(int)
    cleaned["day_of_week"] = cleaned["date_time"].dt.dayofweek.astype(int)
    cleaned["month"] = cleaned["date_time"].dt.month.astype(int)
    cleaned["is_weekend"] = (cleaned["day_of_week"] >= 5).astype(int)
    cleaned["is_holiday"] = (cleaned["holiday"].astype(str) != "None").astype(int)
    cleaned["is_wet"] = (
        (cleaned["rain_1h"] > 0)
        | (cleaned["snow_1h"] > 0)
        | cleaned["weather_main"].isin(["Rain", "Snow", "Drizzle", "Thunderstorm"])
    ).astype(int)
    cleaned["hour_sin"] = np.sin(2.0 * np.pi * cleaned["hour"] / 24.0)
    cleaned["hour_cos"] = np.cos(2.0 * np.pi * cleaned["hour"] / 24.0)

    cleaned["congestion_binary"] = (cleaned["traffic_volume"] >= BINARY_THRESHOLD).astype(int)
    cleaned["congestion_level"] = np.where(
        cleaned["traffic_volume"] < LOW_MEDIUM_THRESHOLD,
        0,
        np.where(cleaned["traffic_volume"] < MEDIUM_HIGH_THRESHOLD, 1, 2),
    ).astype(int)
    return cleaned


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
    """Build a leakage-free standardized split for supervised congestion classification."""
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


def compute_hourly_arrival_profiles(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Extract normalized 24-hour empirical demand curves from cleaned UCI 492 data."""
    weekday_dry = df[(df["is_weekend"] == 0) & (df["is_wet"] == 0)]
    weekday_wet = df[(df["is_weekend"] == 0) & (df["is_wet"] == 1)]
    weekend = df[df["is_weekend"] == 1]

    def hourly_curve(sub: pd.DataFrame, fallback: pd.DataFrame) -> np.ndarray:
        source = sub if len(sub) > 100 else fallback
        means = source.groupby("hour")["traffic_volume"].mean().reindex(range(24)).ffill().bfill()
        return means.to_numpy(dtype=np.float64)

    wd_dry = hourly_curve(weekday_dry, df)
    wd_wet = hourly_curve(weekday_wet, weekday_dry)
    wknd = hourly_curve(weekend, df)

    global_peak = float(max(wd_dry.max(), wd_wet.max(), wknd.max(), 1.0))
    return {
        "weekday_normal": wd_dry / global_peak,
        "weekday_rush": np.clip((wd_dry / global_peak) * 1.18, 0.05, 1.0),
        "rainy_rush": np.clip((wd_wet / global_peak) * 1.22, 0.05, 1.0),
        "weekend": wknd / global_peak,
    }


def make_synthetic_2d(
    kind: str = "xor", n_samples: int = 400, seed: int = 42, noise: float = 0.16
) -> DatasetSplit:
    """Create canonical 2D linear vs nonlinear classification benchmarks."""
    rng = np.random.default_rng(seed)
    if kind == "linear":
        X = rng.normal(0.0, 1.0, size=(n_samples, 2))
        y = ((X[:, 0] + 0.8 * X[:, 1]) > 0.0).astype(np.int64)
        # Push points slightly away from the margin so the classes are cleanly separable.
        margin = X[:, 0] + 0.8 * X[:, 1]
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
