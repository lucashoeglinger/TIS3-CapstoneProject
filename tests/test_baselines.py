"""Tests for models/baselines.py.

Usage
-----
From the repository root::

    uv run --locked pytest tests/test_baselines.py -v
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import numpy as np
import pandas as pd
import pytest

from models.baselines import drift, mean_forecast, moving_average, naive, seasonal_naive


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def df(vals, col="level_cm"):
    return pd.DataFrame({col: vals}, dtype="float64")


# ----------------------------------------------------------------------------
# Naive and seasonal naive
# ----------------------------------------------------------------------------
def test_naive_repeats_last_value():
    data = df([120.0, 135.0, 142.5])
    np.testing.assert_array_equal(naive(data, "level_cm", horizon=4), [142.5, 142.5, 142.5, 142.5])


def test_naive_negative_water_levels():
    data = df([-30.0, -18.5])
    np.testing.assert_array_equal(naive(data, "level_cm", horizon=3), [-18.5, -18.5, -18.5])



def test_seasonal_naive_exact_cycle():
    data = df([10.0, 20.0, 30.0, 40.0])
    preds = seasonal_naive(data, "level_cm", horizon=4, season_length=4)
    np.testing.assert_array_equal(preds, [10.0, 20.0, 30.0, 40.0])


def test_seasonal_naive_horizon_longer_than_season():
    data = df([100.0, 110.0, 120.0])
    preds = seasonal_naive(data, "level_cm", horizon=5, season_length=3)
    np.testing.assert_array_equal(preds, [100.0, 110.0, 120.0, 100.0, 110.0])


def test_seasonal_naive_horizon_shorter_than_season():
    data = df([10.0, 20.0, 30.0, 40.0])
    preds = seasonal_naive(data, "level_cm", horizon=2, season_length=4)
    np.testing.assert_array_equal(preds, [10.0, 20.0])


def test_seasonal_naive_uses_trailing_cycle_only():
    data = df([999.0, 888.0, 10.0, 20.0, 30.0])
    preds = seasonal_naive(data, "level_cm", horizon=3, season_length=3)
    np.testing.assert_array_equal(preds, [10.0, 20.0, 30.0])


# ----------------------------------------------------------------------------
# Mean, moving average and drift
# ----------------------------------------------------------------------------
def test_mean_forecast_mixed_positive_and_negative():
    # Ensures signed mean (-20 + 20 = 0) rather than mean of magnitudes
    data = df([-20.0, 20.0])
    np.testing.assert_array_equal(mean_forecast(data, "level_cm", horizon=3), [0.0, 0.0, 0.0])


def test_moving_average_trailing_window():
    data = df([100.0, 10.0, 20.0, 30.0])
    preds = moving_average(data, "level_cm", horizon=2, window=3)
    np.testing.assert_array_equal(preds, [20.0, 20.0])



def test_drift_extrapolates_linear_slope():
    # (40 - 10) / (4 - 1) = +10 per step
    data = df([10.0, 25.0, 15.0, 40.0])
    preds = drift(data, "level_cm", horizon=3)
    np.testing.assert_allclose(preds, [50.0, 60.0, 70.0])


def test_drift_flat_series_matches_naive():
    data = df([15.0, 15.0, 15.0])
    np.testing.assert_allclose(drift(data, "level_cm", horizon=3), [15.0, 15.0, 15.0])


def test_drift_single_element_returns_nan():
    # len(y) == 1 causes 0 / 0 -> NaN rather than crashing
    data = df([15.0])
    preds = drift(data, "level_cm", horizon=2)
    assert np.isnan(preds).all()



@pytest.mark.parametrize(
    "fn,kwargs",
    [
        (naive, {}),
        (seasonal_naive, {"season_length": 3}),
        (mean_forecast, {}),
        (moving_average, {"window": 2}),
        (drift, {}),
    ],
)


# ----------------------------------------------------------------------------
# Shared behaviour
# ----------------------------------------------------------------------------
def test_baselines_shape_and_no_mutation(fn, kwargs):
    data = df([10.0, 20.0, 30.0, 40.0])
    original = data.copy()

    preds = fn(data, "level_cm", horizon=5, **kwargs)
    assert preds.shape == (5,)
    pd.testing.assert_frame_equal(data, original)
