"""Tests for models/final_pred.py, with a fake classical model so nothing is trained."""
import pandas as pd
import pytest

from models import classical_ml as cm
from models.final_pred import run_final

ISSUE = pd.Timestamp("2026-12-30")


def fake_rows(models, days=31):
    dates = pd.date_range("2027-01-01", periods=days)
    return pd.concat([pd.DataFrame({"date": dates, "issue_date": ISSUE, "target_year": 2027,
                                    "model": m, "model_class": "classical_ml", "y_pred": 300.0})
                      for m in models], ignore_index=True)


@pytest.fixture(autouse=True)
def fake_classical(monkeypatch):
    monkeypatch.setattr(cm, "submission_issue_date", lambda clean, year: ISSUE)
    monkeypatch.setattr(cm, "fit_predict", lambda clean, issue, year, models, features: fake_rows(models))


def test_returns_all_of_january():
    preds = run_final(None, None, "Ridge", year=2027)
    assert list(preds["model"].unique()) == ["Ridge"]
    assert list(preds["date"]) == list(pd.date_range("2027-01-01", "2027-01-31"))
    assert (preds["issue_date"] == ISSUE).all()


def test_incomplete_forecast_is_rejected(monkeypatch):
    monkeypatch.setattr(cm, "fit_predict", lambda *a: fake_rows(["Ridge"], days=30))
    with pytest.raises(ValueError):
        run_final(None, None, "Ridge", year=2027)


def test_unknown_model():
    with pytest.raises(ValueError, match="unknown model"):
        run_final(None, None, "nope", year=2027)


def test_auto_needs_validation_runs():
    with pytest.raises(ValueError, match="validation"):
        run_final(None, None, "auto", year=2027)
