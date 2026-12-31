from types import SimpleNamespace
import numpy as np, pandas as pd, pytest
from models.final_pred import REGISTRY, Forecaster, run_final

class Fake(Forecaster):
    def predict(self, ctx):  # echoes the last level it was given
        return np.full((self.cfg.horizon, 3), ctx["level"].iloc[-1])

def test_uses_all_data_and_starts_next_day(monkeypatch):
    monkeypatch.setitem(REGISTRY, "fake", Fake)
    df = pd.DataFrame({"ds": pd.date_range("2026-01-01", periods=30), "level": np.arange(30.0)})
    cfg = SimpleNamespace(horizon=5, quantiles=[0.1, 0.5, 0.9])
    pred = run_final(df[:10], df[10:20], df[20:], cfg, SimpleNamespace(series_id="x"), model="fake")
    assert (pred["0.5"] == 29).all()
    assert list(pred["ds"]) == list(pd.date_range("2026-01-31", periods=5))

def test_unknown_model():
    with pytest.raises(ValueError):
        run_final(None, None, None, None, None, model="nope")