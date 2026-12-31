"""Leakage and date tests for the January/winter backtest."""
import importlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from models import neural as nm

# EDIT if your backtest file has another name
bt = importlib.import_module("models.neural_backtest")


@pytest.fixture
def run(tmp_path, monkeypatch):
    ds = pd.date_range("2020-01-01", "2024-02-15")
    level = np.arange(len(ds), dtype=float)  # value = position, so leaks are easy to spot
    path = tmp_path / "raw.parquet"
    pd.DataFrame({"ds": ds, "level_cm": level}).to_parquet(path, index=False)

    issue = pd.Timestamp("2023-12-30")
    dates = pd.date_range("2024-01-01", "2024-01-31")
    cases = [("january", issue, dates)]
    monkeypatch.setattr(bt.cm, "run_cases", lambda *a: cases)
    monkeypatch.setattr(bt.cm, "forecast_cases", lambda c: c)
    seen = {"fit": [], "predict": [], "chronos": []}

    class Pipeline:
        def predict_df(self, context, prediction_length, **k):
            seen["chronos"].append(context["ds"].max())
            future = pd.date_range(context["ds"].max() + pd.Timedelta(days=1), periods=prediction_length)
            return pd.DataFrame({"ds": future, "0.5": 1.0})

    class NF:
        def __init__(self, models, freq):
            self.name = models[0]

        def fit(self, df, val_size):
            seen["fit"].append(df["ds"].max())

        def predict(self, df, futr_df=None):
            seen["predict"].append(df["ds"].max())
            return pd.DataFrame({self.name: np.zeros(bt.HORIZON)})

    monkeypatch.setattr(bt, "NeuralForecast", NF)
    monkeypatch.setattr(bt.nm, "_build_model", lambda name, *a: name)
    cfg = nm.Config(data_path=path, use_weather=False, use_ae=False)
    preds = bt.fold(None, cfg, 2024, "january", Pipeline())
    return preds, seen, issue, dates


def test_nothing_sees_past_the_issue_date(run):
    _, seen, issue, _ = run
    for name, latest in seen.items():
        assert latest and max(latest) == issue, name


def test_every_model_covers_all_of_january(run):
    preds, _, _, dates = run
    assert set(preds["model"]) == {"Chronos-3", *bt.NEURAL_MODELS, "Ensemble"}
    for _, group in preds.groupby("model"):
        assert list(group["date"]) == list(dates)
    assert preds["y_pred"].notna().all()


def test_ensemble_is_the_weighted_mean(run):
    preds = run[0]
    wide = preds.pivot(index="date", columns="model", values="y_pred")
    w = nm.DEFAULT_ENSEMBLE_WEIGHTS
    expected = w["chronos"] * wide["Chronos-3"] + sum(w[m] * wide[m] for m in bt.NEURAL_MODELS)
    np.testing.assert_allclose(wide["Ensemble"], expected / sum(w.values()))
