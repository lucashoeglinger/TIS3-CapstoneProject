"""Meta-learner for the January water level: combines the statistical, classical ML and neural runs.

It reads predictions.parquet from their run folders. The combination method is chosen and fitted
on the validation winters only; the test winters are scored afterwards.

Run from the repository root (give one run folder per model family)::

    uv run python -m models.meta_learner \\
        --validation STAT_WINTER_VAL CLASSICAL_WINTER_VAL NEURAL_WINTER_VAL \\
        --test       STAT_WINTER_TEST CLASSICAL_WINTER_TEST NEURAL_WINTER_TEST \\
        --forecast   STAT_FORECAST CLASSICAL_FORECAST NEURAL_FORECAST
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from models import classical_ml as cm
from utils import viz

KEY = ["target_year", "issue_date", "date"]
SKIP = {"Ensemble"}              # already a combination of other inputs
MIN_WINTERS = 6                  # winters needed before a method is scored
LEAD_BINS = [0, 7, 16, 99]       # leads 1-7, 8-16, 17+


def load(runs: list[Path]) -> pd.DataFrame:
    """One row per forecast case, one column per model."""
    preds = pd.concat([pd.read_parquet(Path(r) / "predictions.parquet") for r in runs], ignore_index=True)
    preds = preds[~preds["model"].isin(SKIP) & (preds["model_class"] != "baseline")]
    preds["issue_date"] = pd.to_datetime(preds["issue_date"]).astype("datetime64[ns]")
    preds["date"] = pd.to_datetime(preds["date"]).astype("datetime64[ns]")
    if preds.duplicated([*KEY, "model"]).any():
        raise ValueError("a model appears twice: give only one run per model family")
    wide = preds.pivot(index=KEY, columns="model", values="y_pred")
    if wide.isna().any().any():
        missing = wide.isna().sum()
        raise ValueError(f"the runs do not cover the same forecasts, missing rows per model:\n{missing[missing > 0]}")
    return wide


def truth(wide: pd.DataFrame, clean: pd.DataFrame) -> pd.Series:
    obs = viz.observed_level(clean)
    obs.index = obs.index.astype("datetime64[ns]")
    return pd.Series(obs.reindex(wide.index.get_level_values("date")).to_numpy(), index=wide.index)


def convex_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights >= 0 that sum to 1 and minimise the absolute error (solved as a linear program)."""
    n, k = X.shape
    cost = np.r_[np.zeros(k), np.ones(2 * n)]
    errors = sparse.hstack([sparse.csr_matrix(X), sparse.eye(n), -sparse.eye(n)])
    total = sparse.csr_matrix(np.r_[np.ones(k), np.zeros(2 * n)])
    res = linprog(cost, A_eq=sparse.vstack([errors, total]).tocsr(), b_eq=np.r_[y, 1.0],
                  bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"weight optimisation failed: {res.message}")
    return res.x[:k]


def leads(wide: pd.DataFrame) -> np.ndarray:
    days = (wide.index.get_level_values("date") - wide.index.get_level_values("issue_date")).days
    return np.digitize(days, LEAD_BINS, right=True) - 1


# Each method learns from (X, y) and returns a function X_new -> forecast.
def fit_mean(X, y):
    return lambda new: new.mean(axis=1).to_numpy()


def fit_median(X, y):
    return lambda new: new.median(axis=1).to_numpy()


def fit_best_single(X, y):
    best = X.sub(y, axis=0).abs().mean().idxmin()
    fit_best_single.weights = {best: 1.0}
    return lambda new: new[best].to_numpy()


def fit_weighted(X, y):
    w = convex_weights(X.to_numpy(), y.to_numpy())
    fit_weighted.weights = dict(zip(X.columns, w.round(4).tolist()))
    return lambda new: new[X.columns].to_numpy() @ w


def fit_weighted_by_lead(X, y):
    group = leads(X)
    w = {g: convex_weights(X[group == g].to_numpy(), y[group == g].to_numpy()) for g in np.unique(group)}
    fit_weighted_by_lead.weights = {f"lead bin {g}": dict(zip(X.columns, v.round(4).tolist()))
                                    for g, v in w.items()}

    def predict(new):
        out, new_group = np.empty(len(new)), leads(new)
        for g, v in w.items():
            out[new_group == g] = new.loc[new_group == g, X.columns].to_numpy() @ v
        return out
    return predict


METHODS = {"Mean": fit_mean, "Median": fit_median, "Best single": fit_best_single,
           "Weighted": fit_weighted, "Weighted by lead": fit_weighted_by_lead}


def expanding_validation(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Forecast each validation winter with a method fitted on earlier winters only."""
    year = X.index.get_level_values("target_year")
    winters = sorted(year.unique())
    if len(winters) <= MIN_WINTERS:
        raise ValueError(f"need more than {MIN_WINTERS} validation winters")
    out = []
    for winter in winters[MIN_WINTERS:]:
        past, now = year < winter, year == winter
        out.append(pd.DataFrame({name: fit(X[past], y[past])(X[now]) for name, fit in METHODS.items()},
                                index=X.index[now]))
    return pd.concat(out)


def score(forecasts: pd.DataFrame, y: pd.Series, clean: pd.DataFrame) -> pd.DataFrame:
    """MAE, and winter by winter against the 30-day moving average."""
    cases = [(year, issue, pd.DatetimeIndex(g.index.get_level_values("date")))
             for (year, issue), g in forecasts.groupby(level=["target_year", "issue_date"])]
    base = cm.all_baselines(clean, cases)
    base["issue_date"] = pd.to_datetime(base["issue_date"]).astype("datetime64[ns]")
    base["date"] = pd.to_datetime(base["date"]).astype("datetime64[ns]")
    base = base.pivot(index=KEY, columns="model", values="y_pred").reindex(forecasts.index)
    everything = forecasts.join(base).dropna()
    everything = everything[y.reindex(everything.index).notna()]
    error = everything.sub(y.reindex(everything.index), axis=0).abs()
    mae = error.groupby(level="target_year").mean()
    diff = mae.sub(mae["Moving average (30 d)"], axis=0)
    return pd.DataFrame({"mae_cm": mae.mean(), "diff_vs_ref_cm": diff.mean(),
                         "winters_better": (diff < 0).sum(), "winters": len(diff)}).sort_values("mae_cm").round(2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--validation", nargs="+", type=Path, required=True)
    p.add_argument("--test", nargs="+", type=Path)
    p.add_argument("--forecast", nargs="+", type=Path)
    p.add_argument("--year", type=int, default=viz.TARGET_YEAR)
    p.add_argument("--data", type=Path, default=viz.PROCESSED / "kienstock_clean.parquet")
    a = p.parse_args()

    clean = pd.read_parquet(a.data)
    X = load(a.validation)
    y = truth(X, clean)
    X, y = X[y.notna()], y[y.notna()]
    if X.index.get_level_values("target_year").max() > cm.WINTER_TUNE_YEARS.stop - 1:
        raise ValueError("the validation runs contain test winters")

    combined = expanding_validation(X, y)
    val_scores = score(combined.join(X), y, clean)
    selected = val_scores.loc[val_scores.index.isin(METHODS), "mae_cm"].idxmin()
    final = METHODS[selected](X, y)          # fitted on all validation winters
    weights = getattr(METHODS[selected], "weights", None)
    print("validation (each winter forecast from earlier winters):\n" + val_scores.to_string())
    print(f"\nselected on validation: {selected}\nweights: {json.dumps(weights, indent=2)}")

    run = cm.new_run_dir(cm.OUT_DIR, "meta")
    val_scores.to_csv(run / "validation_scores.csv")

    if a.test:
        T = load(a.test)[X.columns]
        t_scores = score(T.assign(**{"Meta": final(T)}), truth(T, clean), clean)
        t_scores.to_csv(run / "test_scores.csv")
        print("\ntest:\n" + t_scores.to_string())

    if a.forecast:
        F = load(a.forecast)[X.columns]
        dates = F.index.get_level_values("date")
        out = pd.DataFrame({"date": dates, "y_pred": final(F), "model": "Meta"})
        cm.write_january_csv(out, "Meta", run / "january.csv", a.year)
        print("\nJanuary forecast written")

    (run / "run.json").write_text(json.dumps(
        {"selected": selected, "weights": weights, "inputs": list(X.columns),
         "validation": [r.name for r in a.validation], "test": [r.name for r in a.test or []],
         "forecast": [r.name for r in a.forecast or []]}, indent=2))
    print(f"written to {run}")


if __name__ == "__main__":
    main()
