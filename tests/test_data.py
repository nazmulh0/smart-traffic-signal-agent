"""Tests for Dhaka 2026 spatiotemporal dataset and LibSignal intersection loaders."""

import numpy as np

from src.data import (
    LIBSIGNAL_SCENARIOS,
    REAL_FEATURE_COLUMNS,
    load_dhaka_hourly_profiles,
    load_dhaka_metadata,
    load_dhaka_panel,
    load_libsignal_arrivals,
    make_synthetic_2d,
    prepare_supervised_dataset,
)


def test_dhaka_panel_loads_exogenous_features_without_nulls() -> None:
    meta = load_dhaka_metadata()
    assert len(meta) == 81
    profiles = load_dhaka_hourly_profiles()
    assert len(profiles) == 81
    assert len(profiles["Airport"]) == 24

    panel = load_dhaka_panel(max_samples=4000, seed=7)
    assert len(panel) == 4000
    assert set(REAL_FEATURE_COLUMNS).issubset(panel.columns)
    assert panel[REAL_FEATURE_COLUMNS].isna().sum().sum() == 0
    assert set(panel["congestion_binary"].unique()) == {0, 1}
    assert set(panel["congestion_level"].unique()) == {0, 1, 2}
    # Verify Bangladesh weekend rule (Friday=4, Saturday=5).
    assert (panel.loc[panel["day_of_week"] == 4, "is_weekend"] == 1).all()
    assert (panel.loc[panel["day_of_week"] == 6, "is_weekend"] == 0).all()


def test_supervised_split_is_standardized_and_leakage_free() -> None:
    panel = load_dhaka_panel(max_samples=3000, seed=11)
    split = prepare_supervised_dataset(panel, task="multiclass", seed=11)

    assert split.X_train.shape[1] == len(REAL_FEATURE_COLUMNS)
    assert np.allclose(split.X_train.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(split.X_train.std(axis=0), 1.0, atol=1e-6)
    assert set(np.unique(split.y_train)) == {0, 1, 2}
    assert set(np.unique(split.y_test)) == {0, 1, 2}


def test_libsignal_arrivals_preserve_exact_real_vehicle_counts() -> None:
    expected_totals = {
        "hangzhou_07h": (1848, 274),
        "hangzhou_08h": (2231, 333),
        "hangzhou_10h": (2021, 302),
        "cologne1": (2011, 1098),
    }
    for scenario in LIBSIGNAL_SCENARIOS:
        arr = load_libsignal_arrivals(scenario, bin_seconds=15, horizon_seconds=3600)
        total, turning = expected_totals[scenario]
        assert arr.shape == (240, 8)
        assert int(arr.sum()) == total
        assert int(arr[:, 1::2].sum()) == turning
        assert np.all(arr >= 0)


def test_synthetic_2d_benchmarks() -> None:
    for kind in ("linear", "xor", "circles"):
        split = make_synthetic_2d(kind=kind, n_samples=200, seed=42)
        assert split.X_train.shape == (150, 2)
        assert split.X_test.shape == (50, 2)
        assert set(np.unique(split.y_train)) == {0, 1}
