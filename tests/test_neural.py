"""Tests for models/neural.py. No model downloads or GPU needed."""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from models import neural as nm

needs_torch = pytest.mark.skipif(not hasattr(torch, "arange"), reason="real torch not installed")


def make_cfg(tmp_path, level, **kw):
    path = tmp_path / "river_clean.parquet"
    ds = pd.date_range("2018-01-01", periods=len(level))
    pd.DataFrame({"ds": ds, "level_cm": level}).to_parquet(path, index=False)
    return nm.Config(data_path=path, use_weather=False, use_ae=False, **kw)


def series(n=1500):
    return 300 + 50 * np.sin(np.arange(n) * 2 * np.pi / 365.25) + np.random.default_rng(0).normal(0, 10, n)


def frame(n):
    return pd.DataFrame({"ds": pd.date_range("2024-01-01", periods=n), "level": np.arange(n, dtype=float),
                         "clim": np.zeros(n)})


# ----------------------------------------------------------------------------
# Data preparation
# ----------------------------------------------------------------------------
def test_split_is_ordered_and_complete(tmp_path):
    train, val, test, _ = nm.load_and_split_data(make_cfg(tmp_path, series(1000)))
    assert len(train) == 700 and len(train) + len(val) + len(test) == 1000
    assert train["ds"].max() < val["ds"].min() and val["ds"].max() < test["ds"].min()


def test_missing_days_are_forward_filled(tmp_path):
    cfg = make_cfg(tmp_path, series(1000))
    raw = pd.read_parquet(cfg.data_path)
    raw.drop(index=500).to_parquet(cfg.data_path, index=False)
    df = pd.concat(nm.load_and_split_data(cfg)[:3], ignore_index=True)
    assert len(df) == 1000
    assert df["level"].iloc[500] == df["level"].iloc[499]


@pytest.mark.parametrize("window", [None, 1])
def test_future_levels_do_not_change_the_past(tmp_path, window):
    level = series()
    changed = level.copy()
    changed[1300:] += 500
    results = []
    for values in (level, changed):
        parts = nm.load_and_split_data(make_cfg(tmp_path, values, clim_window_years=window))
        results.append((pd.concat(parts[:3], ignore_index=True), parts[3]))
    (a, meta_a), (b, meta_b) = results
    pd.testing.assert_frame_equal(a.iloc[:1300], b.iloc[:1300])
    assert meta_a == meta_b


def test_cutoffs_end_at_the_last_row():
    cfg = nm.Config(horizon=30, step_size=30)
    assert nm._cutoff_positions(frame(200), frame(100), cfg) == [110, 140, 170]


def run_temp_blocks(monkeypatch, horizon, step_size):
    """Returns the river cutoffs and the positions where temperature blocks start."""
    starts = []

    def fake_predict(_, __, level=None, df=None):
        starts.extend(int(u) for u in df["unique_id"].unique())
        rows = []
        for uid, g in df.groupby("unique_id"):
            for d in pd.date_range(g["ds"].iloc[-1] + pd.Timedelta(days=1), periods=horizon):
                rows.append((uid, d, 0.0))
        return pd.DataFrame(rows, columns=["unique_id", "ds", "tavg"]).set_index("unique_id")

    monkeypatch.setitem(sys.modules, "smn_weather_prediction", SimpleNamespace(predict_neural=fake_predict))
    n = 800
    df = frame(n).assign(unique_id="r")
    cfg = nm.Config(horizon=horizon, step_size=step_size, temp_model_path="unused")
    nm._build_temp_forecast_col(df, pd.DataFrame({"tavg": np.zeros(n)}), cfg, train_end=600)
    return nm._cutoff_positions(df, df.iloc[-150:], cfg), starts


def test_temp_blocks_line_up_when_step_equals_horizon(monkeypatch):
    cutoffs, starts = run_temp_blocks(monkeypatch, 30, 30)
    assert set(cutoffs) <= set(starts)


@pytest.mark.xfail(strict=True, reason="BUG: blocks step by horizon, cutoffs by step_size, "
                                       "so later blocks see temperatures after the cutoff")
def test_temp_blocks_line_up_when_step_differs(monkeypatch):
    cutoffs, starts = run_temp_blocks(monkeypatch, 31, 30)
    assert set(cutoffs) <= set(starts)


# ----------------------------------------------------------------------------
# Chronos windows
# ----------------------------------------------------------------------------
def test_chronos_windows_only_see_the_past(monkeypatch):
    class FakePipeline:
        @classmethod
        def from_pretrained(cls, *a, **k):
            return cls()

        def predict_df(self, df, prediction_length, **k):
            rows = []
            for uid, g in df.groupby("unique_id"):
                for d in pd.date_range(g["ds"].iloc[-1] + pd.Timedelta(days=1), periods=prediction_length):
                    rows.append({"unique_id": uid, "ds": d, "0.1": 0.0, "0.5": g["level"].iloc[-1], "0.9": 0.0})
            return pd.DataFrame(rows)

    monkeypatch.setattr(nm, "Chronos3Pipeline", FakePipeline)
    df = frame(200)
    cfg = nm.Config(use_weather=False, use_ae=False, device="cpu")
    pred = nm.run_chronos(df[:100], df[100:120], df[120:], cfg, SimpleNamespace(series_id="r", scale=1.0))
    level = df.set_index("ds")["level"]
    assert (pred["0.5"].to_numpy() == level.loc[pred["cutoff"]].to_numpy()).all()
    assert pred["ds"].max() == df["ds"].max()


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
def test_baselines_and_ensemble():
    df = frame(40)
    ds, cutoff = df["ds"].iloc[10:13], df["ds"].iloc[9]
    c3 = pd.DataFrame({"ds": ds, "cutoff": cutoff, "0.5": 10.0})
    nf = pd.DataFrame({"ds": ds, "cutoff": cutoff, "DLinear": 20.0})
    cfg = nm.Config(ensemble_weights={"chronos": 3.0, "DLinear": 1.0})
    out = nm.collect_predictions(df, c3, nf, ["DLinear"], cfg, SimpleNamespace(phi=0.5))
    assert (out["naive"] == 9).all()
    assert (out["ensemble"] == 12.5).all()
    np.testing.assert_allclose(out["damped_persistence"], [4.5, 2.25, 1.125])


def test_horizon_scores():
    ds = pd.date_range("2024-01-02", periods=3)
    preds = pd.DataFrame({"cutoff": pd.Timestamp("2024-01-01"), "y_true": 10.0, "naive": 6.0, "m": 8.0}, index=ds)
    row = nm.evaluate_by_horizon(preds, ["m"], [2]).iloc[0]
    assert (row["n"], row["mae"], row["skill_vs_naive"]) == (1, 2.0, 0.5)


# ----------------------------------------------------------------------------
# Torch pieces
# ----------------------------------------------------------------------------
@needs_torch
def test_last_value_norm_uses_last_observed_value():
    x = torch.tensor([[[1.0], [2.0], [5.0], [9.0]]])
    mask = torch.tensor([[[1.0], [1.0], [1.0], [0.0]]])
    norm = nm.LastValueNorm()
    z = norm.transform(x, mask)
    assert z[0, :, 0].tolist() == [-4.0, -3.0, 0.0, 4.0]
    assert torch.equal(norm.inverse_transform(z), x)
