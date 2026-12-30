"""Checks for models/statistical.py (issue #10), including the fixed-origin January forecast.

Usage
-----
From the repository root::

    uv run --locked pytest tests/test_statistical.py -v
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import json

import numpy as np
import pandas as pd
import pytest

from models import classical_ml as cm
from models import statistical as stat


# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------
@pytest.fixture
def clean():
    dates = pd.date_range("2018-01-01", "2024-01-31")
    rng = np.random.default_rng(42)
    level = 250 + 30 * np.sin(2 * np.pi * dates.day_of_year / 365.25) + rng.normal(0, 10, len(dates))
    return pd.DataFrame({"level_cm": level, "provisional": False, "level_imputed": False}, index=dates)


# ----------------------------------------------------------------------------
# Leakage, selection and refresh checks
# ----------------------------------------------------------------------------
def test_no_future_information_and_january_format(clean, tmp_path):
    cases = cm.forecast_cases(cm.run_cases(clean, [2024]))
    issue = pd.Timestamp("2023-12-30")
    preds = stat.fold(clean, cases)
    clean.loc[clean.index > issue, "level_cm"] = 9999
    pd.testing.assert_frame_equal(stat.fold(clean, cases), preds)
    cm.check_run(preds, [2024], stat.MODELS, cases)
    assert set(preds.model_class) == {"statistical"}
    assert len(preds) == 31 * len(stat.MODELS)
    export = cm.write_january_csv(preds, stat.MODELS[0], tmp_path / "january.csv", 2024)
    assert export.date.tolist() == pd.date_range("2024-01-01", periods=31).strftime("%Y-%m-%d").tolist()


def test_leads_skip_december_31(clean):
    issue = pd.Timestamp("2023-12-30")
    train = stat.history(clean, issue)
    fitted = stat.fit_models(train)
    dates = pd.date_range("2023-12-31", periods=32)
    full = stat.predict(fitted, train, dates)
    january = stat.predict(fitted, train, dates[1:])
    for name in stat.MODELS:
        np.testing.assert_allclose(january[name], full[name][1:])


@pytest.mark.parametrize("flag", ["level_imputed", "provisional"])
def test_origin_must_be_observed(clean, flag):
    issue = pd.Timestamp("2023-12-30")
    clean.loc[issue, flag] = True
    with pytest.raises(ValueError, match="no final observed"):
        stat.history(clean, issue)


def test_winter_updates_cannot_see_later_observations(clean):
    cases = cm.winter_cases(clean, 2023)[:2]
    first = stat.fold(clean, cases)
    clean.loc["2022-11-16":, "level_cm"] = 400
    pd.testing.assert_frame_equal(stat.fold(clean, cases), first)


def test_selection_rejects_test_years_and_baselines(tmp_path):
    info = dict(command="backtest", years=[2000, 2016], origins="winter", models=stat.MODELS, train_years=stat.TRAIN_YEARS)
    path = tmp_path / "run.json"
    path.write_text(json.dumps(info))
    pd.DataFrame({"model": stat.MODELS + ["Persistence"],
                  "model_class": ["statistical"] * 4 + ["baseline"],
                  "mae_cm": [4, 3, 2, 5, 1]}).to_csv(tmp_path / "scores.csv", index=False)
    assert stat.select_model(tmp_path) == "SARIMAX"
    path.write_text(json.dumps(dict(info, years=[2017, 2026])))
    with pytest.raises(ValueError, match="validation"):
        stat.select_model(tmp_path)


def test_refresh_keeps_completed_days_only(clean, monkeypatch):
    class Response:
        def json(self):
            return {"station": "kienstock", "interval": "daily", "data": [
                {"observed_at": "2023-12-29T00:00:00Z", "level_cm": 210},
                {"observed_at": "2023-12-30T00:00:00Z", "level_cm": 215},
                {"observed_at": "2023-12-31T00:00:00Z", "level_cm": 400},
            ]}

    monkeypatch.setattr(stat.loader, "get", lambda *args, **kwargs: Response())
    clean = clean.loc[:"2023-12-30"].copy()
    clean.loc["2023-12-29", "level_cm"] = 210
    clean.loc["2023-12-30", "provisional"] = True
    issue = pd.Timestamp("2023-12-30")
    refreshed = stat.refresh_levels(clean, issue)
    assert refreshed.index.max() == issue
    assert refreshed.loc[issue, "level_cm"] == 215
    assert clean.loc[issue, "provisional"]
    clean.loc["2023-12-29", "level_cm"] = 222
    with pytest.raises(ValueError, match="overlap"):
        stat.refresh_levels(clean, issue)
