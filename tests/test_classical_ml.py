"""Leakage, guard and format checks for models/classical_ml.py (one fold, LightGBM only).
Needs the files in data/processed/.

Usage
-----
From the repository root::

    uv run --locked pytest tests/test_classical_ml.py -v
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import pandas as pd
import pytest

from models import classical_ml as cm
from utils import viz


# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def data():
    return viz.load_processed()


@pytest.fixture(scope="module")
def fold(data):
    issue = viz.issue_dates([2020])[2020]                 # 30 Dec 2019
    feat, clim = cm.fold_features(data["clean"], issue)
    return issue, feat, clim


# ----------------------------------------------------------------------------
# Features and leakage
# ----------------------------------------------------------------------------
def test_issue_date_is_30_december():
    assert viz.issue_dates([2027])[2027] == pd.Timestamp("2026-12-30")


def test_features_stop_at_issue_date(fold):
    issue, feat, _ = fold
    assert feat.index.max() <= issue


def test_changing_future_levels_cannot_change_fold(data):
    issue = pd.Timestamp("2016-12-30")
    clean = data["clean"]
    feat, clim = cm.fold_features(clean, issue)
    changed = clean.copy()
    changed.loc[changed.index > issue, "level_cm"] += 1_000
    other_feat, other_clim = cm.fold_features(changed, issue)
    pd.testing.assert_frame_equal(clim, other_clim)
    pd.testing.assert_frame_equal(feat, other_feat)


def test_no_training_target_after_issue(data, fold):
    issue, feat, clim = fold
    train = cm.training_table(data["clean"], feat, clim, cutoff=issue)
    assert train["date"].max() <= issue
    assert train["h"].between(1, cm.MAX_HORIZON).all()


def test_training_target_is_change_from_observed_level(data, fold):
    issue, feat, clim = fold
    train = cm.training_table(data["clean"], feat, clim, cutoff=issue)
    obs = viz.observed_level(data["clean"])
    assert obs.reindex(train["date"]).notna().all()
    assert obs.reindex(train["issue_date"]).notna().all()
    pd.testing.assert_series_equal((train["y"] + train["level_cm"]).reset_index(drop=True),
                                   obs.reindex(train["date"]).reset_index(drop=True), check_names=False)


def test_imputed_issue_day_is_rejected(data):
    clean = data["clean"].copy()
    issue = pd.Timestamp("2019-12-30")
    clean.loc[issue, "level_imputed"] = True
    with pytest.raises(ValueError, match="issue date"):
        cm.fold_features(clean, issue)


def test_lead_outside_training_range_is_rejected(data):
    issue = pd.Timestamp("2019-12-01")                  # 31 Jan would be 61 days ahead
    feat, clim = cm.fold_features(data["clean"], issue)
    with pytest.raises(ValueError, match="leads"):
        cm.forecast_rows(feat, clim, issue, 2020)


def test_forecast_rows_cover_january(fold):
    issue, feat, clim = fold
    x = cm.forecast_rows(feat, clim, issue, 2020)
    assert len(x) == 31 and x["date"].min() == pd.Timestamp("2020-01-01")
    assert x["h"].tolist() == list(range(2, 33))


def test_predictions_match_viz_contract_and_run_check(data, fold):
    issue, _, _ = fold
    preds = cm.fit_predict(data["clean"], issue, 2020, models=["LightGBM"])
    viz.check_predictions(preds)
    cm.check_run(preds, [2020], ["LightGBM"])
    with pytest.raises(ValueError, match="expected the models"):
        cm.check_run(preds, [2020], ["LightGBM", "XGBoost"])


def test_select_model_uses_lowest_validation_error():
    scores = pd.DataFrame({"model": ["Persistence", "A", "B"],
                           "model_class": ["baseline", "classical_ml", "classical_ml"],
                           "mae_cm": [1.0, 5.0, 3.0]})
    assert cm.select_model(scores) == "B"


def test_baselines_use_only_the_past(data):
    clean = data["clean"]
    issue = pd.Timestamp("2019-12-30")
    a = cm.all_baselines(clean, {2020: issue})
    later = clean.copy()
    later.loc[issue + pd.Timedelta(days=1):, "level_cm"] = 9999.0
    b = cm.all_baselines(later, {2020: issue})
    pd.testing.assert_frame_equal(a, b)
    assert set(a["model"]) == {"Climatology", "Persistence", "Damped anomaly", "Moving average (30 d)", "Drift"}
    assert len(a) == 5 * 31


# ----------------------------------------------------------------------------
# Submission guards (31 Dec)
# ----------------------------------------------------------------------------
def test_submission_origin_is_capped_at_30_december(data):
    clean = data["clean"].loc[:"2020-01-10"]               # a "rerun after New Year"
    assert cm.submission_issue_date(clean, 2020) == pd.Timestamp("2019-12-30")


def test_submission_refuses_when_30_december_is_missing(data):
    clean = data["clean"].loc[:"2019-12-20"]               # data feed too old
    with pytest.raises(ValueError, match="no final observed level"):
        cm.submission_issue_date(clean, 2020)
    with pytest.raises(ValueError, match="trained horizon"):
        cm.submission_issue_date(clean, 2020, "2019-12-20")         # 31 Jan would be 42 days ahead
    later = data["clean"].loc[:"2020-01-10"]
    with pytest.raises(ValueError, match="later than 30 December"):
        cm.submission_issue_date(later, 2020, "2019-12-31")
    assert cm.submission_issue_date(later, 2020, "2019-12-28") == pd.Timestamp("2019-12-28")


def _january_preds(year=2020, n=31, value=300.0):
    dates = pd.date_range(f"{year}-01-01", periods=n)
    return pd.DataFrame({"date": dates, "model": "XGBoost", "y_pred": value})


def test_january_csv_round_trip(tmp_path):
    out = cm.write_january_csv(_january_preds(), "XGBoost", tmp_path / "january.csv", 2020)
    back = pd.read_csv(tmp_path / "january.csv")
    assert list(back.columns) == ["date", "level_cm"] and len(back) == 31
    assert back["date"].iloc[0] == "2020-01-01" and (back["level_cm"] == 300.0).all()
    assert len(out) == 31


@pytest.mark.parametrize("bad", ["empty", "missing", "duplicate", "inf"])
def test_january_csv_rejects_bad_series(tmp_path, bad):
    p = _january_preds()
    if bad == "empty":
        p = p.assign(model="Ridge")
    elif bad == "missing":
        p = p.iloc[1:]
    elif bad == "duplicate":
        p = pd.concat([p, p.iloc[[3]]])
    else:
        p.loc[5, "y_pred"] = float("inf")
    with pytest.raises(ValueError):
        cm.write_january_csv(p, "XGBoost", tmp_path / "january.csv", 2020)


def test_run_check_rejects_other_issue_date(data, fold):
    issue, _, _ = fold
    preds = cm.fit_predict(data["clean"], issue, 2020, models=["LightGBM"])
    with pytest.raises(ValueError, match="wrong forecast dates"):
        cm.check_run(preds.assign(issue_date=issue - pd.Timedelta(days=1)), [2020], ["LightGBM"])


# ----------------------------------------------------------------------------
# Winter backtest and weather
# ----------------------------------------------------------------------------
def test_winter_cases_use_the_real_leads(data):
    cases = cm.winter_cases(data["clean"], 2020)
    assert len(cases) == 8
    assert cases[0][1] == pd.Timestamp("2019-11-01") and cases[-1][1] == pd.Timestamp("2020-02-15")
    for _, origin, dates in cases:
        assert ((dates - origin).days == cm.LEADS).all()


def test_winter_fold_cannot_see_after_its_origins(data):
    clean = data["clean"]
    a = cm.fit_winter(clean, 2020, ["LightGBM"])
    later = clean.copy()
    later.loc["2020-02-16":, "level_cm"] += 1_000         # after the last origin
    b = cm.fit_winter(later, 2020, ["LightGBM"])
    pd.testing.assert_frame_equal(a, b)
    # one model per winter: a change between 1 Nov and an origin moves only the later origins
    mid = clean.copy()
    mid.loc["2019-12-20":"2019-12-31", "level_cm"] += 100
    c = cm.fit_winter(mid, 2020, ["LightGBM"])
    early = a["issue_date"] <= pd.Timestamp("2019-12-15")
    pd.testing.assert_frame_equal(a[early], c[early])


def test_weather_features_only_look_back():
    w = cm.weather_features()
    assert set(cm.WEATHER_FEATURES) == set(w.columns)
    day = pd.Timestamp("2015-06-10")
    raw = pd.read_parquet(cm.WEATHER_DIR / "liezen.parquet")
    assert w.at[day, "liezen_prcp_7"] == pytest.approx(raw.loc["2015-06-04":"2015-06-10", "prcp"].sum())


def test_paired_by_winter_counts_winters():
    rows = []
    for y in (2001, 2002, 2003):
        for m, err in (("Moving average (30 d)", 10.0), ("A", 5.0 if y < 2003 else 20.0)):
            d = pd.date_range(f"{y}-01-01", periods=3)
            rows.append(pd.DataFrame({"date": d, "issue_date": pd.Timestamp(y - 1, 12, 30), "target_year": y,
                                      "model": m, "model_class": "baseline", "y_true": 100.0,
                                      "y_pred": 100.0 + err}))
    out = cm.paired_by_winter(pd.concat(rows, ignore_index=True))
    assert out.loc["A", "winters_better"] == 2 and out.loc["A", "winters"] == 3
    assert out.loc["A", "diff_vs_ref_cm"] == pytest.approx(0.0)


def test_weather_model_fits_and_uses_only_past_weather(data):
    w = cm.weather_features()
    issue = pd.Timestamp("2019-12-30")
    feats = cm.FEATURE_SETS["level+weather"]
    a = cm.fit_predict(data["clean"], issue, 2020, ["LightGBM"], feats, w)
    later = w.copy()
    later.loc[issue + pd.Timedelta(days=1):] = 999.0
    b = cm.fit_predict(data["clean"], issue, 2020, ["LightGBM"], feats, later)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 31 and a["y_pred"].notna().all()


def test_make_model_params_override_only_given_settings():
    m = cm.make_model("LightGBM", {"num_leaves": 7})
    assert m.get_params()["num_leaves"] == 7
    assert m.get_params()["min_child_samples"] == cm.make_model("LightGBM").get_params()["min_child_samples"]


def test_run_check_rejects_a_shifted_target_day(data, fold):
    issue, _, _ = fold
    preds = cm.fit_predict(data["clean"], issue, 2020, models=["LightGBM"])
    bad = preds.copy()
    bad.loc[bad["date"] == "2020-01-31", "date"] = pd.Timestamp("2020-02-01")   # same count, wrong day
    with pytest.raises(ValueError, match="wrong forecast dates"):
        cm.check_run(bad, [2020], ["LightGBM"])


def test_validation_run_must_be_the_winter_validation(tmp_path):
    import json
    pd.DataFrame({"model": ["XGBoost", "Ridge", "Moving average (30 d)"],
                  "model_class": ["classical_ml", "classical_ml", "baseline"],
                  "mae_cm": [2.0, 3.0, 1.0]}).to_csv(tmp_path / "scores.csv", index=False)
    info = {"origins": "winter", "years": [2000, 2016], "features": "level"}
    (tmp_path / "run.json").write_text(json.dumps(info))
    assert cm.check_validation_run(tmp_path, "level") == "XGBoost"
    with pytest.raises(ValueError, match="not the winter validation run"):
        cm.check_validation_run(tmp_path, "level+weather")
    (tmp_path / "run.json").write_text(json.dumps({**info, "years": [2017, 2026]}))
    with pytest.raises(ValueError, match="not the winter validation run"):
        cm.check_validation_run(tmp_path, "level")


def test_pinned_validation_run_selects_lightgbm():
    assert cm.check_validation_run(cm.VALIDATION_RUN, "level") == "LightGBM"
