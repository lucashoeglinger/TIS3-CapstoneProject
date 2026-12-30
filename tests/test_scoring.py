"""Tests for utils/scoring.py.

Usage
-----
From the repository root::

    uv run --locked pytest tests/test_scoring.py -v
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import pytest
import numpy as np
import pandas as pd
from utils.scoring import (
    _valid_pair, mae, nse, log_nse, kge_components,
    skill_score, threshold_event_scores, flood_peak_error, wmape,
)   


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def s(vals, idx=None):
    if idx is None:
        idx = range(len(vals))
    return pd.Series(vals, index=idx, dtype="float64")   

# --- _valid_pair: alignment & filtering ---


# ----------------------------------------------------------------------------
# Metric tests
# ----------------------------------------------------------------------------
def test_valid_pair_drops_nan_and_inf():
    yt = s([1.0, np.nan, 3.0, np.inf])
    yp = s([2.0, 2.0, np.nan, 4.0])
    yt_v, yp_v = _valid_pair(yt, yp)
    assert list(yt_v) == [1.0]
    assert list(yp_v) == [2.0]

def test_valid_pair_inner_join():
    yt = s([1.0, 2.0], idx=["a", "b"])
    yp = s([3.0, 4.0], idx=["b", "c"])
    yt_v, yp_v = _valid_pair(yt, yp)
    assert list(yt_v) == [2.0]
    assert list(yp_v) == [3.0]


# --- mae / bias: basic arithmetic ---

def test_mae_basic():
    yt = s([-10.0, 0.0, 10.0])
    yp = s([-8.0, 2.0, 6.0])  # errors: +2, +2, -4 -> mae = 8/3
    assert mae(yt, yp) == pytest.approx(8.0 / 3.0)


# --- negative water levels (gauge datum < 0 cm) ---

def test_flood_peak_negative_levels():
    yt = s([-30.0, -10.0, -25.0])
    yp = s([-28.0, -8.0, -20.0])  # true_max = -10, pred_max = -8 -> +20%
    result = flood_peak_error(yt, yp)
    assert result["peak_err_cm"] == 2.0
    assert result["peak_err_pct"] == 20.0


def test_wmape_mixed_positive_and_negative():
    # Ensures denominator sums |y_true| (20 + 20 = 40) rather than cancelling to 0
    yt = s([-20.0, 20.0])
    yp = s([-18.0, 22.0])  # total abs error = 4 -> 4 / 40 * 100 = 10%
    assert wmape(yt, yp) == 10.0

# --- nse: guards ---

def test_nse_perfect():
    assert nse(s([10, 20, 30]), s([10, 20, 30])) == pytest.approx(1.0)

def test_nse_zero_variance_returns_nan():
    assert np.isnan(nse(s([5, 5, 5]), s([5, 5, 5])))

def test_nse_single_element_returns_nan():
    assert np.isnan(nse(s([5.0]), s([5.0])))

def test_nse_worse_than_mean():
    assert nse(s([10, 20, 30]), s([0, 0, 0])) < 0

# --- log_nse: negative levels below offset ---

def test_log_nse_handles_negative_levels():
    yt = s([-5.0, 0.0, 5.0, 10.0])
    yp = s([-4.0, 1.0, 6.0, 11.0])
    val = log_nse(yt, yp, offset_cm=10.0)
    assert -np.inf < val <= 1.0

def test_log_nse_all_below_offset_returns_nan():
    yt = s([-20.0, -15.0])
    yp = s([-20.0, -15.0])
    assert np.isnan(log_nse(yt, yp, offset_cm=10.0))

# --- kge: guards ---

def test_kge_zero_mean_returns_nan():
    # mean(y_true) == 0 → beta undefined
    yt = s([-5.0, 0.0, 5.0])
    yp = s([-4.0, 1.0, 4.0])
    result = kge_components(yt, yp)
    assert np.isnan(result["kge"])

def test_kge_perfect():
    yt = s([10, 20, 30, 40])
    result = kge_components(yt, yt.copy())
    assert result["kge"] == pytest.approx(1.0)
    assert result["r"] == pytest.approx(1.0)
    assert result["alpha"] == pytest.approx(1.0)
    assert result["beta"] == pytest.approx(1.0)

# --- skill_score: three-way alignment ---

def test_skill_score_disjoint_indices_returns_nan():
    yt = s([1.0, 2.0], idx=["a", "b"])
    yp = s([1.0, 2.0], idx=["a", "b"])
    yr = s([1.0, 2.0], idx=["c", "d"])
    assert np.isnan(skill_score(yt, yp, yr))

# --- threshold_event_scores: empty categories ---

def test_threshold_no_events():
    yt = s([100.0, 200.0, 300.0])
    yp = s([110.0, 210.0, 310.0])
    result = threshold_event_scores(yt, yp, threshold_cm=50.0, below=True)
    assert result["n_events"] == 0
    assert np.isnan(result["pod"])

def test_threshold_all_false_alarms():
    yt = s([100.0, 200.0])
    yp = s([30.0, 40.0])
    result = threshold_event_scores(yt, yp, threshold_cm=50.0, below=True)
    assert np.isnan(result["pod"])
    assert result["far"] == 1.0
    assert result["csi"] == 0.0   

# --- flood_peak_error: tied maxima ---

def test_flood_peak_tied_max_uses_first():
    idx = pd.date_range("2025-01-01", periods=4, freq="D")
    yt = s([100, 200, 200, 150], idx=idx)
    yp = s([110, 190, 210, 160], idx=idx)
    result = flood_peak_error(yt, yp)

    assert result["peak_lag_days"] == 1.0

# --- wmape: zero denominator ---

def test_wmape_all_zero_true():
    assert np.isnan(wmape(s([0, 0, 0]), s([1, 2, 3])))   
