"""Simple baseline forecasts (naive, seasonal naive, mean, moving average, drift,
structural). Each function takes a history DataFrame and returns ``horizon`` values.

Usage
-----
This file is a library module: it is imported, not run. From the repository root::

    uv sync --locked
    uv run --locked pytest tests/test_baselines.py -v
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Baseline forecasts
# ----------------------------------------------------------------------------
def naive(input_df, col, horizon):
    last_val = input_df[col].iloc[-1]
    return np.repeat(last_val, horizon)


def seasonal_naive(input_df, col, horizon, season_length):
    last_season = input_df[col].iloc[-season_length:].values
    return np.resize(last_season, horizon)


def mean_forecast(input_df, col, horizon):
    avg = input_df[col].mean()
    return np.repeat(avg, horizon)


def moving_average(input_df, col, horizon, window):
    avg = input_df[col].iloc[-window:].mean()
    return np.repeat(avg, horizon)


def drift(input_df, col, horizon):
    y = input_df[col]
    slope = (y.iloc[-1] - y.iloc[0]) / (len(y) - 1)
    return y.iloc[-1] + slope * np.arange(1, horizon + 1)


def structural(alpha, beta, input_df, col, horizon, season_length):
    """
        alpha -> float: proportion of drift
        beta -> float: proportion of seasonality
    """

    if(alpha + beta != 1):
        raise ValueError("Alpha + Beta has to be equal to 1")

    return alpha * drift(input_df, col, horizon) + beta * seasonal_naive(input_df, col, horizon, season_length)
