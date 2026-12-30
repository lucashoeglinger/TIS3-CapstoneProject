"""Kienstock statistical forecasts (issue #10): ARIMA, Decomposition + AR, SARIMAX
and SARIMAX local.

Usage
-----
From the repository root::

    uv run --locked python -m models.statistical backtest --years 2007 2016                  # January, validation
    uv run --locked python -m models.statistical backtest --years 2017 2026                  # January, test
    uv run --locked python -m models.statistical backtest --origins winter --years 2000 2016
    uv run --locked python -m models.statistical backtest --origins winter --years 2017 2026
    uv run --locked python -m models.statistical forecast --validation PATH_TO_WINTER_VALIDATION_RUN
    uv run --locked python -m models.statistical --help

``forecast --refresh`` fetches missing recent levels from DanubeAlert in memory,
without changing the tracked data files. ``--validation`` must point to the
2000-2016 winter run; the model with the lowest MAE in it is selected.

Experiments and results: misc/notebooks/05-statistical-models.ipynb
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import classical_ml as cm
from utils import load_kienstock as loader
from utils import process_kienstock as prep
from utils import viz


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
MODELS = ["ARIMA", "Decomposition + AR", "SARIMAX", "SARIMAX local"]
TRAIN_YEARS = 15


# ----------------------------------------------------------------------------
# Data preparation
# ----------------------------------------------------------------------------
def refresh_levels(clean, issue):
    """Append completed DanubeAlert days in memory, leaving tracked input files alone."""
    today = pd.Timestamp.now(tz=loader.TZ).tz_localize(None).normalize()
    if issue >= today:
        raise ValueError(f"{issue.date()} is not a completed day in Austria yet")
    observed = viz.observed_level(clean).loc[:issue]
    last = observed.last_valid_index()
    if last == issue:
        return clean
    response = loader.get(loader.DANUBEALERT_URL, interval="daily",
                          **{"from": f"{last.date()}T00:00:00Z", "to": f"{issue.date()}T23:59:59Z"})
    payload = response.json()
    if payload.get("station") != "kienstock" or payload.get("interval") != "daily" or not payload.get("data"):
        raise ValueError("Expected daily Kienstock readings")
    new = loader.parse_danubealert(payload)["level_cm"].loc[:issue]
    if new.get(last) != observed.loc[last]:
        raise ValueError("DanubeAlert overlap differs from the saved data. Check the source.")
    new = new.loc[new.index > last]
    if not new.between(*prep.LEVEL_RANGE_CM).all():
        raise ValueError("Out-of-range gauge reading")
    return pd.concat([observed.loc[:last], new]).to_frame("level_cm")


def calendar(dates):
    """Annual and half-year cycles. All regressors are known before January."""
    angle = 2 * np.pi * (dates - pd.Timestamp("1978-01-01")).days.to_numpy() / 365.2425
    return np.column_stack([np.ones(len(dates)), np.sin(angle), np.cos(angle),
                            np.sin(2 * angle), np.cos(2 * angle)])


def history(clean, issue):
    """Only real observations through the origin. Fill small internal gaps from the past."""
    cm.check_issue_day(clean, issue)
    start = issue - pd.DateOffset(years=TRAIN_YEARS)
    level = viz.observed_level(clean).loc[start:issue].asfreq("D").ffill(limit=3)
    if len(level) < 730 or not np.isfinite(level).all() or (level <= 0).any():
        raise ValueError("Need at least two years of positive daily levels without long gaps")
    return level


# ----------------------------------------------------------------------------
# Fit and predict
# ----------------------------------------------------------------------------
def fit_models(level):
    # ARIMA(3,0,0) learns the recent momentum and return towards the long-run mean.
    raw = ARIMA(level.to_numpy(), order=(3, 0, 0)).fit(method="burg")

    # Estimate a repeating seasonal pattern on log levels, then smooth over 31 days.
    # Only the training period contributes to the decomposition.
    log_level = np.log(level.to_numpy())
    parts = seasonal_decompose(log_level, period=365)
    cycle = parts.seasonal[:365]
    cycle = np.convolve(np.pad(cycle, 15, mode="wrap"), np.ones(31) / 31, mode="valid")
    adjusted = log_level - cycle[np.arange(len(level)) % 365]
    residual = ARIMA(adjusted, order=(3, 0, 0)).fit(method="burg")

    # Smooth annual seasonality via exogenous terms instead of 365 state lags.
    model = SARIMAX(log_level, exog=calendar(level.index), order=(3, 0, 0))
    sarimax = model.fit(disp=False, maxiter=100, warn_convergence=False)
    if not sarimax.mle_retvals["converged"]:
        # A flat likelihood can stall the gradient search. Retry the same model
        # without derivatives and still require explicit convergence.
        sarimax = model.fit(method="powell", start_params=sarimax.params, disp=False, maxiter=100)
    if not sarimax.mle_retvals["converged"]:
        raise RuntimeError(f"SARIMAX did not converge through {level.index[-1].date()}")
    return raw, residual, cycle, sarimax


def predict(fitted, level, dates):
    """Use fixed coefficients and update the AR state up to this issue, never beyond."""
    raw, residual, cycle, sarimax = fitted
    issue = level.index[-1]
    steps = (dates - issue).days.to_numpy()
    if steps.min() < 1:
        raise ValueError("Forecast dates must follow the issue date")
    future = pd.date_range(issue + pd.Timedelta(days=1), periods=steps.max())
    # Three observations determine each AR(3) state. Keep 30 to estimate the local shift.
    recent = level.iloc[-30:]
    log_recent = np.log(recent.to_numpy())
    phase = (recent.index - level.index[0]).days.to_numpy() % 365
    future_phase = (future - level.index[0]).days.to_numpy() % 365
    raw_pred = raw.apply(recent.to_numpy()).forecast(len(future))
    ar = residual.apply(log_recent - cycle[phase])
    seasonal_pred = ar.forecast(len(future)) + cycle[future_phase]

    x = calendar(recent.index)
    current = sarimax.apply(log_recent, exog=x)
    log_pred = current.forecast(len(future), exog=calendar(future))

    # A wet or dry month may persist. Shift the seasonal normal halfway toward
    # the recent median departure, keeping short-term momentum in the AR state.
    shift = 0.5 * np.median(log_recent - x @ sarimax.params[:x.shape[1]])
    local = sarimax.apply(log_recent - shift, exog=x)
    local_pred = local.forecast(len(future), exog=calendar(future)) + shift
    values = [raw_pred, np.exp(seasonal_pred), np.exp(log_pred), np.exp(local_pred)]
    return {name: pred[steps - 1] for name, pred in zip(MODELS, values, strict=True)}


# ----------------------------------------------------------------------------
# Backtest and model selection
# ----------------------------------------------------------------------------
def fold(clean, cases):
    """Fit once per winter, updating only observations at the later origins."""
    cutoff = cases[0][1]
    train = history(clean, cutoff)
    fitted = fit_models(train)
    rows = []
    for year, issue, dates in cases:
        available = history(clean, issue)
        # Keep the decomposition anchored to the training start for all origins.
        level = pd.concat([train, available.loc[available.index > cutoff]])
        for name, values in predict(fitted, level, dates).items():
            rows.append(pd.DataFrame({"date": dates, "issue_date": issue, "target_year": year,
                                      "model": name, "model_class": "statistical", "y_pred": values}))
    return pd.concat(rows, ignore_index=True)


def backtest(clean, years, origins):
    frames = []
    for year in years:
        cases = cm.forecast_cases(cm.run_cases(clean, [year], origins))
        if not cases:
            raise ValueError(f"No forecast origins for {year}")
        frames.append(fold(clean, cases))
    preds = pd.concat(frames, ignore_index=True)
    cases = cm.run_cases(clean, years, origins)
    cm.check_run(preds, years, MODELS, cases)
    scores = viz.score_models(cm.with_baselines(preds, clean, cases))
    return preds, scores.sort_values("mae_cm")


def select_model(validation):
    """Use only the shared validation winters, never the test scores."""
    info = json.loads((validation / "run.json").read_text())
    if (info["command"] != "backtest" or info["origins"] != "winter"
            or info["years"] != [2000, 2016] or info["models"] != MODELS
            or info.get("train_years") != TRAIN_YEARS):
        raise ValueError("Expected the statistical winter validation run for 2000-2016")
    scores = pd.read_csv(validation / "scores.csv")
    errors = scores.loc[scores.model_class == "statistical"].set_index("model")["mae_cm"]
    if sorted(errors.index) != sorted(MODELS) or not np.isfinite(errors).all():
        raise ValueError("Missing or invalid validation scores")
    return errors.idxmin()


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["backtest", "forecast"])
    parser.add_argument("--years", nargs=2, type=int, default=[2007, 2016])
    parser.add_argument("--origins", choices=["january", "winter"], default="january")
    parser.add_argument("--year", type=int, default=viz.TARGET_YEAR)
    parser.add_argument("--issue-date")
    parser.add_argument("--refresh", action="store_true", help="forecast only, fetch missing recent levels")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--out", type=Path, default=cm.OUT_DIR)
    parser.add_argument("--data", type=Path, default=viz.PROCESSED / "kienstock_clean.parquet")
    args = parser.parse_args()
    clean = pd.read_parquet(args.data)
    if args.command == "backtest":
        if args.refresh:
            parser.error("--refresh is only for the January forecast")
        first, last = args.years
        preds, scores = backtest(clean, range(first, last + 1), args.origins)
        run = cm.new_run_dir(args.out, f"statistical_{args.origins}_{first}_{last}")
        scores.to_csv(run / "scores.csv", index=False)
        settings = dict(years=args.years, origins=args.origins)
        print(scores[["model", "n", "mae_cm", "rmse_cm", "bias_cm"]].round(2).to_string(index=False))
    else:
        if not args.validation:
            parser.error("forecast requires --validation pointing to the 2000-2016 winter run")
        selected = select_model(args.validation)
        if args.refresh:
            planned = viz.issue_dates([args.year])[args.year]
            origin = pd.Timestamp(args.issue_date).normalize() if args.issue_date else planned
            clean = refresh_levels(clean, origin)
        issue = cm.submission_issue_date(clean, args.year, args.issue_date)
        cases = cm.forecast_cases({args.year: issue})
        preds = fold(clean, cases)
        cm.check_run(preds, [args.year], MODELS, cases)
        preds["selected"] = preds["model"].eq(selected)
        run = cm.new_run_dir(args.out, f"statistical_forecast_{args.year}_issued_{issue.date()}")
        cm.write_january_csv(preds, selected, run / "january.csv", args.year)
        january = preds.loc[preds.selected, ["date", "y_pred"]].rename(columns={"y_pred": "level_cm"})
        january.to_parquet(run / "january.parquet", index=False)
        if args.refresh:
            viz.observed_level(clean).loc[:issue].tail(31).to_csv(run / "recent_levels.csv")
        settings = dict(year=args.year, issue_date=str(issue.date()), selected=selected,
                        validation=args.validation.name, refresh=args.refresh)
        print("Selected", selected)
    preds.to_parquet(run / "predictions.parquet", index=False)
    info = cm.run_info(command=args.command, models=MODELS, train_years=TRAIN_YEARS, **settings)
    info["packages"]["statsmodels"] = statsmodels.__version__
    (run / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Saved to", run)


if __name__ == "__main__":
    main()
