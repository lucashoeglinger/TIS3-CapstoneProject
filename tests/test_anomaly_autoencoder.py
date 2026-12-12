"""
Tests for utils/anomaly_autoencoder.py.

Description
-----------
Unit tests for the deterministic building blocks (data loading, scaling,
windowing, per-day error assignment, flagging, event grouping) plus two
light-weight checks of the learning part (the loss goes down on easy data,
and an injected spike ends up with a high anomaly score end to end).

The exact numbers of a trained network are deliberately not tested, because
they depend on the platform and the PyTorch version.

Usage
-----
    # Install pytest (once)
    uv add --dev pytest

    # Run all tests from the project root (so that `utils` is importable)
    uv run python -m pytest tests/ -v

    # Run a single test
    uv run python -m pytest tests/test_anomaly_autoencoder.py::test_make_windows_skips_nan_windows -v

    # Skip the slower training tests
    uv run python -m pytest tests/ -v -k "not train and not end_to_end"
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from utils.anomaly_autoencoder import (
    Config,
    WindowAutoencoder,
    build_result,
    compute_daily_errors,
    load_data,
    main,
    make_windows,
    scale_features,
    summarise_events,
    train_model,
)


# ----------------------------------------------------------------------------
# Helpers and fixtures
# ----------------------------------------------------------------------------
def make_config(**overrides) -> Config:
    """Config with small, fast defaults; individual fields can be overridden."""
    defaults = dict(
        input_path="unused",
        output_path="unused",
        plot_path="unused",
        window=5,
        hidden_dim=16,
        latent_dim=4,
        epochs=2,
        batch_size=4,
        learning_rate=1e-2,
        quantile=0.95,
        merge_gap_days=3,
        seed=0,
    )
    defaults.update(overrides)
    return Config(**defaults)


class ZeroModel(nn.Module):
    """Reconstructs everything as zero, so the squared error equals x**2."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


# ----------------------------------------------------------------------------
# Data loading and scaling
# ----------------------------------------------------------------------------
def test_load_data_makes_index_daily_and_uses_provisional_level(tmp_path):
    index = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-04"])  # Jan 3 missing
    raw = pd.DataFrame(
        {
            "level_cm": [100.0, 110.0, np.nan],
            "level_provisional_cm": [np.nan, np.nan, 120.0],
            "flow_m3s": [1000.0, 1100.0, 1200.0],
        },
        index=index,
    )
    raw.index.name = "date"
    path = tmp_path / "clean.parquet"
    raw.to_parquet(path)

    loaded = load_data(str(path))

    assert len(loaded) == 4
    assert (loaded.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    assert np.isnan(loaded.loc["2020-01-03", "level_cm"])  # missing date -> NaN row
    assert loaded.loc["2020-01-04", "level_cm"] == 120.0  # provisional fallback


def test_scale_features_is_nan_aware_and_standardises():
    values = np.array([[1.0, 10.0], [2.0, np.nan], [3.0, 30.0], [4.0, 20.0]])

    scaled, mean, std = scale_features(values)

    np.testing.assert_allclose(mean, [2.5, 20.0])
    np.testing.assert_allclose(np.nanmean(scaled, axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.nanstd(scaled, axis=0), 1.0)
    assert np.isnan(scaled[1, 1])  # NaN is preserved


# ----------------------------------------------------------------------------
# Windowing
# ----------------------------------------------------------------------------
def test_make_windows_skips_nan_windows():
    values = np.arange(20, dtype=float).reshape(10, 2)
    values[5, 0] = np.nan  # invalidates the windows starting at 3, 4 and 5

    windows, starts = make_windows(values, window=3)

    np.testing.assert_array_equal(starts, [0, 1, 2, 6, 7])
    assert windows.shape == (5, 3, 2)
    assert windows.dtype == np.float32
    assert not np.isnan(windows).any()
    np.testing.assert_array_equal(windows[0], values[0:3])
    np.testing.assert_array_equal(windows[3], values[6:9])


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def test_autoencoder_output_shape_matches_input():
    model = WindowAutoencoder(window=10, n_features=2, hidden_dim=16, latent_dim=4)

    output = model(torch.zeros(7, 10, 2))

    assert output.shape == (7, 10, 2)


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def test_compute_daily_errors_assigns_error_to_each_covered_day():
    # With a model that outputs zeros, the error of a day is simply value**2,
    # no matter how many windows cover it - so the averaging can be checked.
    n_days, window = 20, 5
    values = np.arange(1, n_days + 1, dtype=float)[:, None] * np.array([0.1, 0.2])
    values[10] = np.nan  # day 10 is not covered by any valid window

    config = make_config(window=window, batch_size=4)  # several batches
    windows, starts = make_windows(values, window)

    daily_error = compute_daily_errors(
        ZeroModel(), windows, starts, n_days, config, torch.device("cpu")
    )

    assert daily_error.shape == (n_days, 2)
    assert np.isnan(daily_error[10]).all()
    covered = np.arange(n_days) != 10
    np.testing.assert_allclose(daily_error[covered], values[covered] ** 2, rtol=1e-5)


# ----------------------------------------------------------------------------
# Flagging and events
# ----------------------------------------------------------------------------
def test_build_result_flags_spike_and_ignores_unscored_days():
    n_days = 100
    index = pd.date_range("2020-01-01", periods=n_days, freq="D", name="date")
    df = pd.DataFrame(
        {
            "level_cm": np.full(n_days, 200.0),
            "flow_m3s": np.full(n_days, 1000.0),
            "level_imputed": False,
            "provisional": False,
        },
        index=index,
    )
    daily_error = np.ones((n_days, 2)) + np.linspace(0, 0.01, n_days)[:, None]
    daily_error[50] = 100.0  # spike
    daily_error[0] = np.nan  # not scored

    result, threshold = build_result(df, daily_error, make_config(quantile=0.95))

    assert threshold == pytest.approx(np.nanquantile(result["anomaly_score"], 0.95))
    assert result["is_anomaly"].iloc[50]
    assert not result["is_anomaly"].iloc[0]  # NaN score is never flagged
    assert result["is_anomaly"].sum() <= 0.05 * result["anomaly_score"].notna().sum() + 1
    assert result["level_imputed"].dtype == bool  # quality flags are carried over


def test_summarise_events_merges_close_days_and_sorts_by_peak_score():
    index = pd.date_range("2020-01-01", periods=30, freq="D", name="date")
    result = pd.DataFrame(
        {
            "level_cm": 200.0,
            "flow_m3s": 1000.0,
            "anomaly_score": 0.1,
            "is_anomaly": False,
        },
        index=index,
    )
    # Event A: Jan 1, 2 and 4 (gap of 2 days <= 3, so one event); event B: Jan 20
    event_a_days = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-04"])
    event_b_days = pd.to_datetime(["2020-01-20"])
    result.loc[event_a_days, "is_anomaly"] = True
    result.loc[event_a_days, "anomaly_score"] = 2.0
    result.loc[event_b_days, "is_anomaly"] = True
    result.loc[event_b_days, "anomaly_score"] = 5.0

    events = summarise_events(result, merge_gap_days=3)

    assert len(events) == 2
    assert events.loc[0, "peak_score"] == 5.0  # sorted by peak score
    assert events.loc[0, "start"] == pd.Timestamp("2020-01-20")
    assert events.loc[1, "n_flagged_days"] == 3
    assert events.loc[1, "start"] == pd.Timestamp("2020-01-01")
    assert events.loc[1, "end"] == pd.Timestamp("2020-01-04")


def test_summarise_events_returns_empty_frame_without_anomalies():
    index = pd.date_range("2020-01-01", periods=5, freq="D")
    result = pd.DataFrame(
        {"level_cm": 1.0, "flow_m3s": 1.0, "anomaly_score": 0.1, "is_anomaly": False},
        index=index,
    )

    assert summarise_events(result, merge_gap_days=3).empty


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def test_train_model_reduces_reconstruction_error():
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(2, 10, 2))  # data lives on a 2-dimensional subspace
    coefficients = rng.normal(size=(256, 2))
    windows = np.einsum("nk,kwf->nwf", coefficients, basis).astype(np.float32)
    tensor = torch.from_numpy(windows)

    torch.manual_seed(0)
    model = WindowAutoencoder(window=10, n_features=2, hidden_dim=16, latent_dim=4)
    config = make_config(window=10, epochs=30, batch_size=32)

    def reconstruction_mse() -> float:
        with torch.no_grad():
            return float(((model(tensor) - tensor) ** 2).mean())

    error_before = reconstruction_mse()
    train_model(model, windows, config, torch.device("cpu"))
    error_after = reconstruction_mse()

    assert error_after < 0.5 * error_before


# ----------------------------------------------------------------------------
# End to end
# ----------------------------------------------------------------------------
def test_main_end_to_end_scores_injected_spike_high(tmp_path):
    n_days = 400
    index = pd.date_range("2020-01-01", periods=n_days, freq="D", name="date")
    rng = np.random.default_rng(0)
    level = 300 + 50 * np.sin(2 * np.pi * np.arange(n_days) / 365) + rng.normal(0, 2, n_days)
    flow = 1500 + 8 * level + rng.normal(0, 20, n_days)
    spike_days = slice(200, 203)
    level[spike_days] += 400
    flow[spike_days] += 3000

    input_path = tmp_path / "clean.parquet"
    output_path = tmp_path / "anomalies.parquet"
    plot_path = tmp_path / "anomalies.png"
    pd.DataFrame({"level_cm": level, "flow_m3s": flow}, index=index).to_parquet(input_path)

    result, events = main(
        [
            "--input", str(input_path),
            "--output", str(output_path),
            "--plot", str(plot_path),
            "--window", "10",
            "--epochs", "20",
            "--quantile", "0.99",
            "--seed", "0",
        ]
    )

    assert output_path.exists() and plot_path.exists()
    assert len(result) == n_days  # the full dataset is scored, no split
    assert result["anomaly_score"].notna().all()
    spike_score = result["anomaly_score"].iloc[201]
    assert spike_score >= result["anomaly_score"].quantile(0.95)
    assert not events.empty
