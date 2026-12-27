"""Tests for UCI 492 traffic dataset loading, cleaning, splits, and arrival profiles."""

import numpy as np

from src.data import (
    DEFAULT_DATASET_PATH,
    REAL_FEATURE_COLUMNS,
    clean_traffic,
    compute_hourly_arrival_profiles,
    load_raw_traffic,
    make_synthetic_2d,
    prepare_supervised_dataset,
)


def test_real_dataset_exists_and_cleans_glitches() -> None:
    raw = load_raw_traffic(DEFAULT_DATASET_PATH)
    assert len(raw) == 48204
    cleaned = clean_traffic(raw)

    assert cleaned["date_time"].is_unique
    assert (cleaned["temp"] >= 200.0).all()
    assert (cleaned["rain_1h"] <= 100.0).all()
    assert set(REAL_FEATURE_COLUMNS).issubset(cleaned.columns)
    assert set(cleaned["congestion_binary"].unique()) == {0, 1}
    assert set(cleaned["congestion_level"].unique()) == {0, 1, 2}


def test_supervised_split_is_standardized_and_leakage_free() -> None:
    cleaned = clean_traffic(load_raw_traffic())
    split = prepare_supervised_dataset(cleaned, task="multiclass", max_samples=1500, seed=7)

    assert split.X_train.shape[1] == len(REAL_FEATURE_COLUMNS)
    assert split.X_test.shape[1] == len(REAL_FEATURE_COLUMNS)
    assert np.allclose(split.X_train.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(split.X_train.std(axis=0), 1.0, atol=1e-6)
    assert set(np.unique(split.y_train)) == {0, 1, 2}
    assert set(np.unique(split.y_test)) == {0, 1, 2}


def test_hourly_arrival_profiles_cover_24_hours() -> None:
    cleaned = clean_traffic(load_raw_traffic())
    profiles = compute_hourly_arrival_profiles(cleaned)

    assert set(profiles) == {"weekday_normal", "weekday_rush", "rainy_rush", "weekend"}
    for curve in profiles.values():
        assert curve.shape == (24,)
        assert np.all((curve >= 0.0) & (curve <= 1.0))
    # Rush-hour morning/evening should exceed 3 AM demand on weekdays.
    assert profiles["weekday_normal"][8] > profiles["weekday_normal"][3]
    assert profiles["weekday_normal"][17] > profiles["weekday_normal"][3]


def test_synthetic_2d_benchmarks() -> None:
    for kind in ("linear", "xor", "circles"):
        split = make_synthetic_2d(kind=kind, n_samples=200, seed=42)
        assert split.X_train.shape == (150, 2)
        assert split.X_test.shape == (50, 2)
        assert set(np.unique(split.y_train)) == {0, 1}
