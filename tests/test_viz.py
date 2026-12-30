"""Tests for utils/viz.py on synthetic data (no files needed): the numbers behind the plots
(leakage, lead times, common cases, ranking), then a smoke test of every plot function.

Usage
-----
From the repository root::

    uv run --locked pytest tests/test_viz.py -v
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from utils import process_kienstock as prep
from utils import viz


# ----------------------------------------------------------------------------
# Helpers and fixtures
# ----------------------------------------------------------------------------
YEARS = [2024, 2025, 2026]
IMPUTED_JAN_DAY = pd.Timestamp("2025-01-10")


def _fake_models(clean, clim, issues) -> pd.DataFrame:
    """Two made-up 'models' so every plot has more than the baselines to show
    (test only): a noisy climatology and a 50/50 mix of climatology and persistence."""
    rng = np.random.default_rng(1)
    rows = []
    for year, issue in issues.items():
        dates = pd.date_range(f"{year}-01-01", f"{year}-01-31")
        c = viz.clim_for_dates(viz.fold_climatology(clean, issue), dates).to_numpy()
        base = pd.DataFrame({"date": dates, "issue_date": issue, "target_year": year})
        rows.append(base.assign(model="Noisy clim", model_class="classical_ml",
                                y_pred=c + rng.normal(0, 10, len(dates))))
        rows.append(base.assign(model="LSTM", model_class="neural",
                                y_pred=0.5 * c + 0.5 * viz.last_observed(clean, issue)))
    return pd.concat(rows, ignore_index=True)


def _make_clean(seed: int = 0) -> pd.DataFrame:
    idx = pd.date_range("1976-01-01", "2026-12-31", freq="D", name="date")
    rng = np.random.default_rng(seed)
    doy = viz._doy365(idx)
    level = 280 + 60 * np.sin(2 * np.pi * doy / 365) + rng.normal(0, 30, len(idx))
    clean = pd.DataFrame({"level_cm": level, "level_imputed": False, "provisional": False}, index=idx)
    clean.loc[IMPUTED_JAN_DAY, "level_imputed"] = True
    return clean


@pytest.fixture(scope="module")
def data():
    clean = _make_clean()
    clim = prep.fit_climatology(clean["level_cm"], prep.CLIM_START, prep.CLIM_END)
    issues = viz.issue_dates(YEARS, month_day=(12, 3))   # early origin: long leads, more to test
    preds = pd.concat([_fake_models(clean, clim, issues), viz.baseline_predictions(clean, issues)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        preds = viz.add_truth(preds, clean)
    return {"clean": clean, "clim": clim,
            "issues": issues, "preds": preds}


def _ok(fig):
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


# ----------------------------------------------------------------------------
# Predictions table, truth, leakage
# ----------------------------------------------------------------------------
def test_horizon_counts_from_issue_date(data):
    p = data["preds"]
    jan1 = p[p["date"] == "2026-01-01"]
    assert (jan1["horizon_days"] == 29).all()          # 3 Dec -> 1 Jan
    assert p["horizon_days"].max() == 59               # 3 Dec -> 31 Jan


def test_imputed_january_day_is_not_scored(data):
    p = data["preds"]
    rows = p[p["date"] == IMPUTED_JAN_DAY]
    assert len(rows) == p["model"].nunique()            # the selection is not empty
    assert rows["y_true"].isna().all()
    scores = _quiet(viz.score_models, p)
    assert (scores["n"] == 31 * len(YEARS) - 1).all()   # every model loses exactly that day


def test_check_predictions_rejects_bad_input():
    with pytest.raises(ValueError, match="lacks columns"):
        viz.check_predictions(pd.DataFrame({"date": [], "model": []}))
    row = {"date": ["2026-01-01"], "model": ["m"], "y_pred": [1.0]}
    with pytest.raises(ValueError, match="unknown model_class"):
        viz.check_predictions(pd.DataFrame({**row, "model_class": ["magic"], "issue_date": ["2025-12-30"]}))
    with pytest.raises(ValueError, match="after its issue_date"):
        viz.check_predictions(pd.DataFrame({**row, "model_class": ["neural"], "issue_date": ["2026-01-05"]}))
    with pytest.raises(ValueError, match="issue_date"):
        viz.check_predictions(pd.DataFrame({**row, "model_class": ["neural"]}))   # no issue_date


def test_persistence_uses_last_really_observed_day(data):
    clean = data["clean"].copy()
    issue = pd.Timestamp("2025-12-03")
    clean.loc[issue, "level_imputed"] = True            # issue day itself is interpolated
    base = viz.baseline_predictions(clean, {2026: issue})
    pers = base.loc[base["model"] == "Persistence", "y_pred"].unique()
    assert pers == pytest.approx([clean.at[issue - pd.Timedelta(days=1), "level_cm"]])


def test_baselines_do_not_see_the_future(data):
    clean = data["clean"]
    issue = pd.Timestamp("2018-12-03")
    before = viz.baseline_predictions(clean, {2019: issue})
    changed = clean.copy()
    changed.loc[issue + pd.Timedelta(days=1):, "level_cm"] += 500  # rewrite everything after the issue
    after = viz.baseline_predictions(changed, {2019: issue})
    pd.testing.assert_frame_equal(before, after)


def test_fold_climatology_excludes_the_target_year(data):
    full = data["clim"]
    fold = viz.fold_climatology(data["clean"], "2018-12-03")
    assert not np.allclose(full["clim_mean"], fold["clim_mean"])


def test_clim_for_dates_leap_day_matches_pipeline(data):
    clim = data["clim"]
    got = viz.clim_for_dates(clim, ["2024-02-29"]).iloc[0]
    assert got == pytest.approx(0.5 * (clim.at[59, "clim_mean"] + clim.at[60, "clim_mean"]))


# ----------------------------------------------------------------------------
# Scoring on common cases
# ----------------------------------------------------------------------------
def test_missing_forecast_day_is_dropped_for_every_model(data):
    p = data["preds"]
    gap = pd.Timestamp("2026-01-15")
    holey = p[~((p["model"] == "LSTM") & (p["date"] == gap))]
    with pytest.warns(UserWarning, match="left out"):
        scores = viz.score_models(holey)
    assert scores["n"].nunique() == 1
    assert scores["n"].iloc[0] == 31 * len(YEARS) - 2


def test_all_nan_model_raises(data):
    p = data["preds"].copy()
    p.loc[p["model"] == "LSTM", "y_pred"] = np.nan
    with pytest.raises(ValueError, match="no day is observed"):
        _quiet(viz.score_models, p)


def test_single_model_scores(data):
    p = data["preds"][data["preds"]["model"] == "Persistence"]
    s = _quiet(viz.score_models, p)
    assert len(s) == 1 and np.isfinite(s["rmse_cm"].iloc[0])
    assert s["ss_pers_rmse"].iloc[0] == pytest.approx(0.0)


def test_score_models_has_both_skill_scores(data):
    s = _quiet(viz.score_models, data["preds"]).set_index("model")
    assert s.at["Climatology", "ss_clim_rmse"] == pytest.approx(0.0)
    assert {"ss_pers_rmse", "model_class"} <= set(s.columns)


def test_best_first_ranking_rules():
    s = pd.DataFrame({"model": ["a", "b", "c"], "rmse_cm": [20.0, 10.0, 15.0],
                      "kge": [0.1, 0.9, 0.5], "bias_cm": [-1.0, 5.0, 2.0]})
    assert viz.best_first(s, "rmse_cm")["model"].tolist() == ["b", "c", "a"]
    assert viz.best_first(s, "kge")["model"].tolist() == ["b", "c", "a"]
    assert viz.best_first(s, "bias_cm")["model"].tolist() == ["a", "c", "b"]
    with pytest.raises(ValueError, match="no ranking rule"):
        viz.best_first(s.assign(kge_alpha=1.0), "kge_alpha")


def test_leaderboard_puts_best_on_top():
    s = pd.DataFrame({"model": ["worse", "better"], "model_class": ["baseline", "neural"],
                      "rmse_cm": [20.0, 10.0], "n": [31, 31]})
    fig = viz.plot_leaderboard(s, metric="rmse_cm")
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    ticks = fig.axes[0].get_yticks()
    assert labels[int(np.argmax(ticks))] == "better"
    plt.close(fig)


def test_issue_dates_default_to_30_december():
    assert viz.issue_dates([2027]) == {2027: pd.Timestamp("2026-12-30")}


def test_january_summary_skips_incomplete_januaries(data):
    j = viz.january_summary(data["clean"])
    assert np.isnan(j.at[2025, "jan_mean"])            # one interpolated day in Jan 2025
    assert j.at[2025, "jan_n_observed"] == 30
    assert j.loc[2026, "jan_mean"] == pytest.approx(data["clean"].loc["2026-01", "level_cm"].mean())


def test_model_with_other_issue_date_shares_no_case(data):
    p = data["preds"].drop(columns=["y_true", "clim_cm", "pers_cm", "horizon_days"])
    shifted = p[p["model"] == "Persistence"].assign(model="Late", issue_date=lambda d: d["issue_date"] + pd.Timedelta(days=1))
    both = pd.concat([p[p["model"] == "Climatology"], shifted])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="same issue dates"):
            viz.common_cases(viz.add_truth(both, data["clean"]))


def test_several_origins_per_winter_are_separate_cases(data):
    p = data["preds"]
    one = p[p["model"].isin(["Climatology", "Persistence"])].drop(columns=["y_true", "clim_cm", "pers_cm", "horizon_days"])
    two = one.assign(issue_date=lambda d: d["issue_date"] - pd.Timedelta(days=14))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        both = viz.add_truth(pd.concat([one, two]), data["clean"])
        s = viz.score_models(both, by="target_year")
    assert (s["n"] <= 62).all() and (s["n"] > 31).any()


# ----------------------------------------------------------------------------
# Plot smoke tests
# ----------------------------------------------------------------------------
def test_data_plots(data):
    _ok(viz.plot_series(data["clean"]))
    _ok(viz.plot_climatology(data["clim"], data["clean"], years=[2025, 2026]))
    _ok(viz.plot_january_history(data["clean"]))


def test_evaluation_plots(data):
    p = data["preds"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = viz.score_models(p)
        _ok(viz.plot_leaderboard(s))
        _ok(viz.plot_leaderboard(s, metric="kge"))
        _ok(viz.plot_leaderboard(s, metric="bias_cm"))
        _ok(viz.plot_class_improvement(s))
        _ok(viz.plot_class_improvement(s, metric="kge", select_by=viz.score_models(p[p["target_year"] < 2026])))
        _ok(viz.plot_forecast_vs_actual(p, data["clean"], issue_date=data["issues"][2026]))
        _ok(viz.plot_error_by_horizon(p))
        _ok(viz.plot_error_by_horizon(p, metric="rmse"))
        _ok(viz.plot_error_by_regime(p))
        _ok(viz.plot_backtest_heatmap(p))
        _ok(viz.plot_backtest_heatmap(p, metric="bias_cm"))


def test_plot_argument_errors(data):
    p = data["preds"]
    with pytest.raises(ValueError, match="no forecast issued"):
        viz.plot_forecast_vs_actual(p, data["clean"], issue_date="2025-12-04")
    with pytest.raises(ValueError, match="'mae' or 'rmse'"):
        viz.plot_error_by_horizon(p, metric="mse")


def test_forecast_plot_shows_one_issue_date(data):
    p = data["preds"]
    two = pd.concat([p, p.assign(issue_date=p["issue_date"] - pd.Timedelta(days=14))])
    issue = data["issues"][2026]
    fig = viz.plot_forecast_vs_actual(two, data["clean"], issue_date=issue, models=["LSTM"])
    assert len(fig.axes[0].lines[-1].get_xdata()) == 31       # the LSTM curve: one forecast, 31 days
    plt.close(fig)


def test_import_does_not_change_global_style():
    import importlib
    before = dict(plt.rcParams)
    importlib.reload(viz)
    assert dict(plt.rcParams) == before


def test_evaluation_report_writes_files(data, tmp_path):
    _quiet(viz.evaluation_report, data["preds"], data["clean"], tmp_path)
    for name in ["scores.csv", "leaderboard.png", "error_by_horizon.png", "backtest_heatmap.png"]:
        assert (tmp_path / name).exists()
