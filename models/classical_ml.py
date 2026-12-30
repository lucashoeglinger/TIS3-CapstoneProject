r"""Classical ML forecasts for the January water level at Kienstock (issue #4).

Usage
-----
From the repository root::

    uv run --locked python models/classical_ml.py backtest --years 2007 2016     # validation
    uv run --locked python models/classical_ml.py backtest --years 2017 2026     # test
    uv run --locked python models/classical_ml.py backtest --origins winter --years 2000 2016 \
        --models LightGBM XGBoost Ridge
    uv run --locked python models/classical_ml.py forecast                       # on 31 Dec 2026
    uv run --locked python models/classical_ml.py forecast --year 2026           # practice run
    uv run --locked python models/classical_ml.py forecast --issue-date 2026-12-29   # late data feed
    uv run --locked python models/classical_ml.py --help

Each command writes a new folder in data/predictions/ with predictions.parquet,
scores.csv (backtests), run.json and, for the forecast, january.csv (date, level_cm).

Description
-----------
Models: Random Forest, XGBoost, LightGBM, SVM (SVR) and Ridge. Every model predicts
the change from the level on the start date, level(t + h) - level(t), with the lead h
as a feature, so one model gives all 31 January days. The real forecast starts on
30 Dec (submission on 31 Dec), so 1 Jan is 2 days ahead. Features and the seasonal
normal only use data up to the start date.

Experiments and results: misc/notebooks/06_classical_ml.ipynb
"""
from __future__ import annotations

# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import process_kienstock as prep  # noqa: E402
from utils import viz  # noqa: E402

DATA_DIR = viz.PROCESSED               # data/processed (written by process_kienstock.py)
OUT_DIR = ROOT / "data" / "predictions"

MODEL_CLASS = "classical_ml"
SEED = 42
N_JOBS = 4                            # fixed thread count: keeps tree models reproducible
TARGET_YEAR = viz.TARGET_YEAR         # 2027
ISSUE_MONTH_DAY = viz.ISSUE_MONTH_DAY # forecast origin: 30 Dec (submission on 31 Dec)
MAX_HORIZON = 35                      # trained leads 1..35 (31 Jan from 30 Dec = 32)
TRAIN_ISSUE_MONTHS = (10, 11, 12, 1, 2, 3)   # training origins: Oct-Mar (chosen on validation)
TUNE_YEARS = range(2007, 2017)        # settings were picked on these Januaries (validation)
TEST_YEARS = range(2017, 2027)        # ... and scored on these (test)
WINTER_TUNE_YEARS = range(2000, 2017)  # winter backtest: validation winters
WINTER_TEST_YEARS = range(2017, 2027)  # ... and test winters

# Feature blocks (we added one block at a time and kept it if validation improved).
LAG_FEATURES = ["level_cm", "lag_1", "lag_7", "lag_14", "lag_28"]
ROLLING_FEATURES = ["mean_7", "mean_30", "mean_60", "min_30", "max_30", "change_14"]
ANOMALY_FEATURES = ["anom_cm", "anom_z", "anom_mean_7", "anom_mean_30", "anom_mean_60", "anom_mean_365"]
TARGET_FEATURES = ["h", "clim_target", "clim_std_target", "clim_gap", "doy_sin_target", "doy_cos_target"]
ALL_STATE_FEATURES = LAG_FEATURES + ROLLING_FEATURES + ANOMALY_FEATURES
STATE_FEATURES = LAG_FEATURES + ROLLING_FEATURES          # selected on validation (see notebook)
FEATURES = STATE_FEATURES + TARGET_FEATURES

# Weather block: sums / means over the past days, at stations upstream of Kienstock.
WEATHER_DIR = viz.PROCESSED / "weather"
WEATHER_STATIONS = ("innsbruck", "liezen", "bad_ischl", "kienstock")
SNOW_STATIONS = ("innsbruck", "liezen")   # Bad Ischl snow is always 0, Kienstock ~always > 0: not credible
WEATHER_FEATURES = []
for _st in WEATHER_STATIONS:
    WEATHER_FEATURES += [f"{_st}_prcp_3", f"{_st}_prcp_7", f"{_st}_prcp_30", f"{_st}_tavg_7"]
    if _st in SNOW_STATIONS:
        WEATHER_FEATURES.append(f"{_st}_snow")
FEATURE_SETS = {"level": FEATURES, "level+weather": FEATURES + WEATHER_FEATURES}
DEFAULT_FEATURE_SET = "level"   # the submission must not depend on a late weather feed

# Winter backtest: one model per winter (cutoff 1 Nov), forecasts from 8 origins.
WINTER_ORIGINS = ((11, 1), (11, 15), (12, 1), (12, 15), (1, 1), (1, 15), (2, 1), (2, 15))
LEADS = np.arange(2, 33)               # the leads of the real forecast (30 Dec -> 1..31 Jan)

DAMPING_PHI = 0.95                     # damped anomaly baseline: how fast today's anomaly fades

MODEL_NAMES = ["RandomForest", "XGBoost", "LightGBM", "SVM", "Ridge"]   # Ridge: linear reference

# The winter validation run that picks the model handed on (level features, 2000-2016).
VALIDATION_RUN = OUT_DIR / "backtest_winter_2000_2016_20261221-201344"


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def make_model(name: str, params: dict | None = None):
    """Fresh, unfitted model with the settings chosen on TUNE_YEARS (see notebook).
    `params` overrides some settings (used in the notebook's grid search)."""
    if name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=300, min_samples_leaf=200, max_features=0.5,
                                      max_samples=0.3, n_jobs=N_JOBS, random_state=SEED)
    elif name == "XGBoost":
        from xgboost import XGBRegressor
        model = XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, min_child_weight=50,
                             subsample=0.7, colsample_bytree=0.8, reg_lambda=5.0,
                             objective="reg:absoluteerror", tree_method="hist",
                             n_jobs=N_JOBS, random_state=SEED)
    elif name == "LightGBM":
        from lightgbm import LGBMRegressor
        model = LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                              subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                              objective="l1", deterministic=True, force_row_wise=True,
                              n_jobs=N_JOBS, random_state=SEED, verbose=-1)
    elif name == "SVM":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVR
        model = make_pipeline(StandardScaler(), SVR(C=1.0, epsilon=5.0, gamma="scale"))
    elif name == "Ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    else:
        raise ValueError(f"unknown model {name!r}; use one of {MODEL_NAMES}")
    if params:
        model.set_params(**params)
    return model


# ----------------------------------------------------------------------------
# Issue dates
# ----------------------------------------------------------------------------
def submission_issue_date(clean: pd.DataFrame, year: int = TARGET_YEAR,
                          issue: pd.Timestamp | None = None) -> pd.Timestamp:
    """The origin of the real forecast: 30 Dec of year-1, the origin every backtest used.
    Newer data (31 Dec) is ignored. Refuses if 30 Dec is not a final observation yet;
    `issue` forces an earlier observed origin (late data feed), at most MAX_HORIZON days
    before 31 January, i.e. 27 Dec at the earliest."""
    planned = viz.issue_dates([year])[year]
    if issue is not None:
        issue = pd.Timestamp(issue).normalize()
        if issue > planned:
            raise ValueError("the forecast origin can not be later than 30 December")
        if (pd.Timestamp(year, 1, 31) - issue).days > MAX_HORIZON:
            raise ValueError(f"31 January would be more than {MAX_HORIZON} days ahead (the trained horizon)")
        return check_issue_day(clean, issue)
    if pd.isna(viz.observed_level(clean).get(planned)):
        raise ValueError(f"no final observed level on {planned.date()} yet. Re-run load_kienstock.py "
                         "and process_kienstock.py, or pass --issue-date to use an earlier origin.")
    return planned


# ----------------------------------------------------------------------------
# Data and features
# ----------------------------------------------------------------------------
def check_issue_day(clean: pd.DataFrame, issue: pd.Timestamp) -> pd.Timestamp:
    """The issue-day level must be a final observation: an interpolated value would have used
    the next day's measurement, a provisional one is only a partial day."""
    issue = pd.Timestamp(issue).normalize()
    if pd.isna(viz.observed_level(clean).get(issue)):
        raise ValueError(f"no final observed water level on the issue date {issue.date()} "
                         "(missing, interpolated or provisional)")
    return issue


def weather_features(folder: Path = WEATHER_DIR) -> pd.DataFrame:
    """Daily weather features; every value only uses that day and the days before it."""
    cols = {}
    for st in WEATHER_STATIONS:
        w = pd.read_parquet(Path(folder) / f"{st}.parquet").asfreq("D")
        for d in (3, 7, 30):
            cols[f"{st}_prcp_{d}"] = w["prcp"].rolling(d).sum()
        cols[f"{st}_tavg_7"] = w["tavg"].rolling(7).mean()
        if st in SNOW_STATIONS:
            cols[f"{st}_snow"] = w["snow"]
    return pd.DataFrame(cols)


def weather_end(weather: pd.DataFrame) -> pd.Timestamp:
    """Last day on which every weather feature is available."""
    return weather.dropna().index.max()


def fold_features(clean: pd.DataFrame, issue: pd.Timestamp, until: pd.Timestamp | None = None,
                  weather: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features up to `until` (default: `issue`), built with a climatology that only knows
    data up to `issue`. Every feature on day t only uses days <= t (rolling windows look back)."""
    issue = check_issue_day(clean, issue)
    until = issue if until is None else pd.Timestamp(until)
    clim = viz.fold_climatology(clean, issue)
    feat = prep.add_features(clean.loc[:until], clim)
    if weather is not None:
        feat = feat.join(weather.loc[:until])
    return feat, clim


def _target_block(issue_days: pd.DatetimeIndex, state: pd.DataFrame, clim: pd.DataFrame,
                  horizons: np.ndarray) -> pd.DataFrame:
    """Cross join issue days x horizons, add target-day features."""
    n_t, n_h = len(issue_days), len(horizons)
    t = np.repeat(issue_days.to_numpy(), n_h)
    h = np.tile(horizons, n_t)
    target = pd.DatetimeIndex(t) + pd.to_timedelta(h, unit="D")
    state_cols = ALL_STATE_FEATURES + [c for c in WEATHER_FEATURES if c in state]
    X = state.reindex(issue_days)[state_cols].to_numpy(dtype="float64").repeat(n_h, axis=0)
    out = pd.DataFrame(X, columns=state_cols)
    out["issue_date"], out["date"], out["h"] = t, target, h
    out["clim_target"] = prep.clim_lookup(clim["clim_mean"], target)
    out["clim_std_target"] = prep.clim_lookup(clim["clim_std"], target)
    out["clim_gap"] = out["clim_target"] - out["level_cm"]
    doy = prep._doy365(target)
    out["doy_sin_target"] = np.sin(2 * np.pi * doy / 365.0)
    out["doy_cos_target"] = np.cos(2 * np.pi * doy / 365.0)
    return out


def training_table(clean: pd.DataFrame, feat: pd.DataFrame, clim: pd.DataFrame,
                   cutoff: pd.Timestamp, max_horizon: int = MAX_HORIZON,
                   required: list[str] | None = None,
                   months: tuple[int, ...] = TRAIN_ISSUE_MONTHS) -> pd.DataFrame:
    """All (issue day t, horizon h) rows whose target t + h was observed by `cutoff`.

    `required`: state columns that must be complete on day t (default: the selected
    STATE_FEATURES; the feature-block experiment passes ALL_STATE_FEATURES so that every
    block is compared on the same rows)."""
    required = STATE_FEATURES if required is None else required
    obs = viz.observed_level(clean).loc[:cutoff]
    state_ok = feat[required].notna().all(axis=1) & obs.reindex(feat.index).notna()
    days = feat.index[state_ok & feat.index.month.isin(months)]
    tab = _target_block(days, feat, clim, np.arange(1, max_horizon + 1))
    tab = tab[tab["date"] <= cutoff]
    tab["y_level"] = tab["date"].map(obs).to_numpy()
    tab = tab.dropna(subset=["y_level"])
    tab["y"] = tab["y_level"] - tab["level_cm"]
    return tab.reset_index(drop=True)


def forecast_rows(feat: pd.DataFrame, clim: pd.DataFrame, issue: pd.Timestamp, year: int,
                  max_horizon: int = MAX_HORIZON) -> pd.DataFrame:
    """Feature rows for 1..31 January of `year`, issued on `issue`."""
    issue = pd.Timestamp(issue).normalize()
    dates = pd.date_range(f"{year}-01-01", f"{year}-01-31", freq="D")
    horizons = (dates - issue).days.to_numpy()
    if horizons.min() < 1 or horizons.max() > max_horizon:
        raise ValueError(f"requested leads {horizons.min()}-{horizons.max()} days, "
                         f"but the models are trained on 1-{max_horizon}")
    if feat.loc[issue, STATE_FEATURES].isna().any():
        raise ValueError(f"incomplete state features on issue date {issue.date()}")
    return _target_block(pd.DatetimeIndex([issue]), feat, clim, horizons)


# ----------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------
def forecast_cases(issues) -> list[tuple[int, pd.Timestamp, pd.DatetimeIndex]]:
    """(target_year, issue date, forecast dates) for every forecast.

    `issues` is {target_year: issue date} (forecast 1-31 January) or a list of such tuples
    (the winter backtest, where the dates are issue date + LEADS)."""
    cases = []
    if isinstance(issues, dict):
        for y, d in issues.items():
            cases.append((int(y), pd.Timestamp(d).normalize(), pd.date_range(f"{y}-01-01", f"{y}-01-31")))
    else:
        for y, d, dates in issues:
            cases.append((int(y), pd.Timestamp(d).normalize(), pd.DatetimeIndex(dates)))
    return cases


def winter_cases(clean: pd.DataFrame, year: int) -> list[tuple[int, pd.Timestamp, pd.DatetimeIndex]]:
    """The winter backtest's forecasts for winter `year` (Nov year-1 .. Feb year). Origins
    without a final observed level are skipped."""
    obs = viz.observed_level(clean)
    out = []
    for m, d in WINTER_ORIGINS:
        origin = pd.Timestamp(year - 1 if m >= 11 else year, m, d)
        if pd.notna(obs.get(origin)):
            out.append((year, origin, origin + pd.to_timedelta(LEADS, unit="D")))
    return out


def all_baselines(clean: pd.DataFrame, issues, window: int = 30, phi: float = DAMPING_PHI) -> pd.DataFrame:
    """The baselines for the same forecasts as the models, using only data observed by
    each issue date:

    * Climatology      day-of-year mean (fitted up to the issue date)
    * Persistence      last observed level
    * Damped anomaly   climatology + phi**h * (today's anomaly): the departure from normal fades
    * Moving average   mean of the last `window` observed days (team, models/baselines.py)
    * Drift            last value plus the average change over the history (team)
    """
    from models import baselines as team

    obs = viz.observed_level(clean)
    rows = []
    for year, issue, dates in forecast_cases(issues):
        clim = viz.fold_climatology(clean, issue)
        hist = obs.loc[:issue].dropna()
        last_level = hist.iloc[-1]
        clim_dates = prep.clim_lookup(clim["clim_mean"], dates)
        anom_now = last_level - prep.clim_lookup(clim["clim_mean"], hist.index[-1:])[0]
        h = (dates - hist.index[-1]).days.to_numpy()
        # the team functions return steps 1..n after the issue date; we pick our lead days
        steps = (dates - issue).days.to_numpy()
        hist_df = hist.to_frame("level_cm")
        base = pd.DataFrame({"date": dates, "issue_date": issue, "target_year": year,
                             "model_class": "baseline"})
        rows += [
            base.assign(model="Climatology", y_pred=clim_dates),
            base.assign(model="Persistence", y_pred=last_level),
            base.assign(model="Damped anomaly", y_pred=clim_dates + phi ** h * anom_now),
            base.assign(model=f"Moving average ({window} d)",
                        y_pred=team.moving_average(hist_df, "level_cm", steps.max(), window)[steps - 1]),
            base.assign(model="Drift", y_pred=team.drift(hist_df, "level_cm", steps.max())[steps - 1]),
        ]
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------
# Fit and predict
# ----------------------------------------------------------------------------
def _fit(train: pd.DataFrame, cols: list[str], models: list[str]) -> dict:
    train = train.dropna(subset=cols)
    fitted = {}
    for name in models:
        rows = train
        if name == "SVM":   # the SVM gets very slow with many rows: fit it on 8000 random rows
            rows = train.sample(n=min(8000, len(train)), random_state=SEED)
        fitted[name] = make_model(name).fit(rows[cols], rows["y"])
    return fitted


def _predict(fitted: dict, x_new: pd.DataFrame, cols: list[str], year: int) -> pd.DataFrame:
    out = []
    for name, model in fitted.items():
        change = model.predict(x_new[cols])
        out.append(pd.DataFrame({
            "date": x_new["date"].to_numpy(), "issue_date": x_new["issue_date"].to_numpy(),
            "target_year": year, "model": name, "model_class": MODEL_CLASS,
            "y_pred": x_new["level_cm"].to_numpy() + change,    # forecast = today's level + change
        }))
    return pd.concat(out, ignore_index=True)


def fit_predict(clean: pd.DataFrame, issue: pd.Timestamp, year: int,
                models: list[str] = MODEL_NAMES, features: list[str] | None = None,
                weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """Train every model on data up to `issue` and forecast January `year` (viz table format)."""
    issue = check_issue_day(clean, issue)
    cols = FEATURES if features is None else features
    feat, clim = fold_features(clean, issue, weather=weather)
    train = training_table(clean, feat, clim, cutoff=issue)
    X_new = forecast_rows(feat, clim, issue, year)
    return _predict(_fit(train, cols, models), X_new, cols, year)


def fit_winter(clean: pd.DataFrame, year: int, models: list[str] = MODEL_NAMES,
               features: list[str] | None = None, weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """Winter backtest fold: train once on data up to 1 Nov (year-1), then forecast from every
    origin in ``winter_cases`` with the leads of the real task (2-32 days)."""
    cols = FEATURES if features is None else features
    train, x_new = winter_tables(clean, year, weather)
    fitted = _fit(train, cols, models)
    return _predict(fitted, x_new, cols, year)


def winter_tables(clean: pd.DataFrame, year: int,
                  weather: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training rows up to 1 Nov of year-1, feature rows of every origin in ``winter_cases``)."""
    cutoff = viz.observed_level(clean).loc[:pd.Timestamp(year - 1, 11, 1)].last_valid_index()
    cases = winter_cases(clean, year)
    feat, clim = fold_features(clean, cutoff, until=cases[-1][1], weather=weather)
    train = training_table(clean, feat.loc[:cutoff], clim, cutoff=cutoff)
    X_new = pd.concat([_target_block(pd.DatetimeIndex([o]), feat, clim, LEADS) for _, o, _ in cases],
                      ignore_index=True)
    return train, X_new


def backtest(clean: pd.DataFrame, years=TEST_YEARS, models: list[str] = MODEL_NAMES,
             features: list[str] | None = None, weather: pd.DataFrame | None = None,
             origins: str = "january") -> pd.DataFrame:
    """origins="january": forecast each past January from 30 Dec of the year before (the lead
    times of the real forecast). origins="winter": see ``fit_winter``. One fold per year,
    trained only on its past (expanding window)."""
    out = []
    for year in years:
        print(f"  fold {year}", flush=True)
        if origins == "winter":
            out.append(fit_winter(clean, year, models, features, weather))
        else:
            issue = viz.issue_dates([year])[year]
            out.append(fit_predict(clean, issue, year, models, features, weather))
    return pd.concat(out, ignore_index=True)


def run_cases(clean: pd.DataFrame, years, origins: str = "january"):
    """The forecasts a run must contain (input for the baselines and ``check_run``)."""
    if origins == "winter":
        cases = []
        for y in years:
            cases += winter_cases(clean, y)
        return cases
    return viz.issue_dates(years)


def check_run(preds: pd.DataFrame, years, models, cases=None) -> pd.DataFrame:
    """Every model must have exactly the expected forecasts: one finite value for every
    (target year, issue date, date) of the run, nothing else."""
    cases = viz.issue_dates(years) if cases is None else cases
    if sorted(preds["model"].unique()) != sorted(models):
        raise ValueError(f"expected the models {sorted(models)}, got {sorted(preds['model'].unique())}")
    if preds.duplicated(["model", "issue_date", "date"]).any() or not np.isfinite(preds["y_pred"]).all():
        raise ValueError("duplicate or non-finite predictions")
    expected = set()
    for year, issue, dates in forecast_cases(cases):
        for d in dates:
            expected.add((year, issue, d))
    for model, g in preds.groupby("model"):
        actual = set(zip(g["target_year"], pd.to_datetime(g["issue_date"]), pd.to_datetime(g["date"])))
        if actual != expected:
            raise ValueError(f"wrong forecast dates or issue dates for {model}")
    return preds


def with_baselines(preds: pd.DataFrame, clean: pd.DataFrame, cases) -> pd.DataFrame:
    """Models + all baselines for the same forecasts, with the observed truth added."""
    return viz.add_truth(pd.concat([preds, all_baselines(clean, cases)], ignore_index=True), clean)


def paired_by_winter(scored: pd.DataFrame, ref: str = "Moving average (30 d)") -> pd.DataFrame:
    """Compare every model with `ref` winter by winter (the days of one winter share their
    starting point, so we count winters, not days).
    Per model: MAE, mean MAE difference to `ref` (negative = better) and winters it beat `ref`."""
    cases = viz.common_cases(scored)
    mae = (cases.assign(ae=(cases["y_pred"] - cases["y_true"]).abs())
           .groupby(["target_year", "model"])["ae"].mean().unstack("model"))
    diff = mae.sub(mae[ref], axis=0)
    out = pd.DataFrame({"mae_cm": mae.mean(), "diff_vs_ref_cm": diff.mean(),
                        "winters_better": (diff < 0).sum(), "winters": len(diff)})
    return out.sort_values("mae_cm").round(2)


def select_model(val_scores: pd.DataFrame, metric: str = "mae_cm") -> str:
    """The classical ML model with the lowest validation error."""
    ml = val_scores[val_scores["model_class"] == MODEL_CLASS]
    return str(ml.sort_values(metric).iloc[0]["model"])


# ----------------------------------------------------------------------------
# Runs: every command writes a new folder, never overwrites
# ----------------------------------------------------------------------------
def _git_rev() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def new_run_dir(out: Path, name: str) -> Path:
    run = Path(out) / f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def run_info(**info) -> dict:
    """What run.json stores: date, code version, package versions and the settings of the run."""
    from importlib.metadata import version
    packages = {p: version(p) for p in ["scikit-learn", "xgboost", "lightgbm", "pandas"]}
    return {"created": datetime.now().isoformat(timespec="seconds"), "git": _git_rev(),
            "packages": packages, **info}


def check_validation_run(val_dir: Path, feature_set: str) -> str:
    """The validation run must be the winter backtest 2000-2016 with the same features;
    returns the classical ML model with the lowest MAE in it."""
    info = json.loads((Path(val_dir) / "run.json").read_text())
    years = [WINTER_TUNE_YEARS.start, WINTER_TUNE_YEARS.stop - 1]
    if info["origins"] != "winter" or info["years"] != years or info["features"] != feature_set:
        raise ValueError(f"{val_dir} is not the winter validation run {years} with features {feature_set!r}")
    return select_model(pd.read_csv(Path(val_dir) / "scores.csv"))


def write_january_csv(preds: pd.DataFrame, selected: str, path: Path, year: int = TARGET_YEAR) -> pd.DataFrame:
    """The submission file: date, level_cm for 1-31 January of the selected model."""
    out = (preds.loc[preds["model"] == selected, ["date", "y_pred"]]
           .rename(columns={"y_pred": "level_cm"}).sort_values("date").reset_index(drop=True))
    expected = pd.date_range(f"{year}-01-01", periods=31, freq="D")
    if not pd.DatetimeIndex(out["date"]).equals(expected) or not np.isfinite(out["level_cm"]).all():
        raise ValueError(f"expected 31 finite values of {selected} for 1-31 January {year}")
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["level_cm"] = out["level_cm"].round(1)
    out.to_csv(path, index=False)
    return out


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["backtest", "forecast"])
    p.add_argument("--out", type=Path, default=OUT_DIR, help="parent folder of the run folders")
    p.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    p.add_argument("--features", default=DEFAULT_FEATURE_SET, choices=list(FEATURE_SETS),
                   help="feature set (default: level only)")
    p.add_argument("--origins", default="january", choices=["january", "winter"],
                   help="backtest: one origin per year (30 Dec) or 8 origins per winter")
    p.add_argument("--years", nargs=2, type=int, default=[TUNE_YEARS.start, TUNE_YEARS.stop - 1],
                   metavar=("FIRST", "LAST"), help="backtest Januaries / winters (inclusive)")
    p.add_argument("--year", type=int, default=TARGET_YEAR,
                   help="forecast: January to forecast (default 2027; use 2026 for a practice run)")
    p.add_argument("--issue-date", default=None,
                   help="forecast: use this origin instead of 30 Dec (only for a late data feed)")
    a = p.parse_args()

    clean = viz.load_processed(DATA_DIR)["clean"]
    features = FEATURE_SETS[a.features]
    weather = weather_features() if "weather" in a.features else None
    settings = {"features": a.features, "models": a.models}

    if a.command == "backtest":
        years = range(a.years[0], a.years[1] + 1)
        cases = run_cases(clean, years, a.origins)
        preds = backtest(clean, years, a.models, features=features, weather=weather, origins=a.origins)
        check_run(preds, years, a.models, cases)
        scored = with_baselines(preds, clean, cases)
        scores = viz.score_models(scored)
        name = "backtest_" if a.origins == "january" else "backtest_winter_"
        if a.features != DEFAULT_FEATURE_SET:
            name += a.features.replace("+", "_") + "_"
        run = new_run_dir(a.out, f"{name}{a.years[0]}_{a.years[1]}")
        preds.to_parquet(run / "predictions.parquet", index=False)
        scores.to_csv(run / "scores.csv", index=False)
        info = run_info(command="backtest", years=a.years, origins=a.origins, **settings)
        print(scores[["model", "model_class", "n", "mae_cm", "rmse_cm", "bias_cm"]]
              .sort_values("mae_cm").round(2).to_string(index=False))
        print("\nwinter by winter against the 30-day moving average:\n" + paired_by_winter(scored).to_string())
    else:
        # the model is picked on a fixed winter validation run (2000-2016) with the same features
        val_dir = VALIDATION_RUN
        selected = check_validation_run(val_dir, a.features)
        if selected not in a.models:
            raise ValueError(f"the validation run selects {selected}, which is not in --models")
        issue = submission_issue_date(clean, a.year, a.issue_date)
        if weather is not None and weather_end(weather) < issue:
            raise ValueError(f"weather data ends {weather_end(weather).date()}, before {issue.date()}: "
                             "refresh it or use --features level")
        preds = fit_predict(clean, issue, a.year, a.models, features, weather)
        preds["selected"] = preds["model"].eq(selected)
        run = new_run_dir(a.out, f"forecast_{a.year}_issued_{issue.date()}")
        preds.to_parquet(run / "predictions.parquet", index=False)
        write_january_csv(preds, selected, run / "january.csv", a.year)
        info = run_info(command="forecast", year=a.year, issue_date=str(issue.date()), selected_model=selected,
                        selected_by=val_dir.name, **settings)
        print(preds.pivot(index="date", columns="model", values="y_pred").round(1).to_string())
        print(f"\nissued {issue.date()}; model handed on (lowest validation MAE): {selected}")
        truth = viz.observed_level(clean).reindex(pd.date_range(f"{a.year}-01-01", f"{a.year}-01-31"))
        if truth.notna().all():   # practice run on a past January: we can already score it
            sel = preds[preds["model"] == selected].set_index("date")["y_pred"]
            print(f"MAE of {selected} against the measured January {a.year}: {(sel - truth).abs().mean():.1f} cm")
    (run / "run.json").write_text(json.dumps(info, indent=2))
    print(f"written to {run}")


if __name__ == "__main__":
    main()
