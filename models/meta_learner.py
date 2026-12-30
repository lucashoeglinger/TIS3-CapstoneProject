r"""Meta-learner (stacking) for the January water level: a model learns from the forecasts
of the two best statistical, classical ML and neural models.

Usage
-----
From the repository root, giving one run folder per model family::

    uv run --locked python -m models.meta_learner \
        --validation STAT_WINTER_VAL CLASSICAL_WINTER_VAL NEURAL_WINTER_VAL \
        --test       STAT_WINTER_TEST CLASSICAL_WINTER_TEST NEURAL_WINTER_TEST \
        --forecast   STAT_FORECAST CLASSICAL_FORECAST NEURAL_FORECAST

``--test`` and ``--forecast`` are optional. Results go to ``data/predictions/meta_<timestamp>/``.

Description
-----------
It reads predictions.parquet from the run folders. The two best models per family,
the meta model and its parameters are chosen and fitted on the validation winters
only; the test winters are scored afterwards.

Experiments and results: misc/notebooks/07_meta_learner.ipynb
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from models import classical_ml as cm
from utils import viz


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
KEY = ["target_year", "issue_date", "date"]
SKIP = {"Ensemble"}              # already a combination of other inputs
MIN_WINTERS = 6                  # winters needed before a method is scored
TOP_PER_FAMILY = 2


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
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


def families(runs: list[Path]) -> dict[str, str]:
    """{model: family} from the model_class column of the runs."""
    preds = pd.concat([pd.read_parquet(Path(r) / "predictions.parquet", columns=["model", "model_class"])
                       for r in runs]).drop_duplicates()
    preds = preds[~preds["model"].isin(SKIP) & (preds["model_class"] != "baseline")]
    return dict(zip(preds["model"], preds["model_class"].replace({"foundation": "neural"})))


def best_per_family(X: pd.DataFrame, y: pd.Series, family: dict[str, str]) -> list[str]:
    """The TOP_PER_FAMILY models with the lowest MAE in each family, judged on x, y only."""
    mae = X.sub(y, axis=0).abs().mean().sort_values()
    return [m for _, g in mae.groupby(mae.index.map(family)) for m in g.index[:TOP_PER_FAMILY]]


def truth(wide: pd.DataFrame, clean: pd.DataFrame) -> pd.Series:
    obs = viz.observed_level(clean)
    obs.index = obs.index.astype("datetime64[ns]")
    return pd.Series(obs.reindex(wide.index.get_level_values("date")).to_numpy(), index=wide.index)


def context(wide: pd.DataFrame, clean: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """What the meta model sees besides the forecasts (all known on the issue date), and the
    issue-day level."""
    obs = viz.observed_level(clean)
    obs.index = obs.index.astype("datetime64[ns]")
    issue = wide.index.get_level_values("issue_date")
    date = wide.index.get_level_values("date")
    level = obs.reindex(issue).to_numpy()
    mean30 = obs.rolling(30, min_periods=20).mean().reindex(issue).to_numpy()
    angle = 2 * np.pi * date.dayofyear.to_numpy() / 365.25
    ctx = pd.DataFrame({"lead": (date - issue).days, "level_minus_mean30": level - mean30,
                        "doy_sin": np.sin(angle), "doy_cos": np.cos(angle)}, index=wide.index)
    return ctx, level


# ----------------------------------------------------------------------------
# Meta models
# ----------------------------------------------------------------------------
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


def stacking(make_model):
    """A regression on the chosen forecasts. Inputs and target are changes from the issue-day
    level, so the model also works at water levels it has not seen often."""
    def fit(X, y, clean, models):
        def table(new):
            ctx, level = context(new, clean)
            changes = new[models].sub(level, axis=0)
            return ctx.assign(spread=changes.std(axis=1), **changes), level

        train, level = table(X)
        model = make_model().fit(train, y.to_numpy() - level)

        def predict(new):
            features, level_new = table(new)
            return level_new + model.predict(features)
        predict.model = model
        return predict
    return fit


def _lightgbm():
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=200,
                         reg_lambda=10.0, objective="l1", random_state=cm.SEED, n_jobs=cm.N_JOBS, verbose=-1)


def _mlp():
    """Small, strongly regularised network, averaged over 5 random starts. Inputs and target
    are standardised."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import VotingRegressor
    from sklearn.neural_network import MLPRegressor

    nets = [(f"mlp{seed}", MLPRegressor(hidden_layer_sizes=(8,), alpha=3.0, learning_rate_init=0.003,
                                        batch_size=256, max_iter=300, random_state=seed))
            for seed in range(cm.SEED, cm.SEED + 5)]
    return TransformedTargetRegressor(make_pipeline(StandardScaler(), VotingRegressor(nets)),
                                      transformer=StandardScaler())


def fit_weighted(X, y, clean, models):
    w = convex_weights(X[models].to_numpy(), y.to_numpy())

    def predict(new):
        return new[models].to_numpy() @ w
    predict.weights = dict(zip(models, w.round(4).tolist()))
    return predict


def fit_mean(X, y, clean, models):
    return lambda new: new[models].mean(axis=1).to_numpy()


# The meta models that can be selected. The plain mean is only a reference.
LEARNERS = {
    "Stack Ridge": stacking(lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0))),
    "Stack LightGBM": stacking(_lightgbm),
    "Stack MLP": stacking(_mlp),
    "Stack weights": fit_weighted,
}
METHODS = {**LEARNERS, "Mean of chosen": fit_mean}


# ----------------------------------------------------------------------------
# Validation and scoring
# ----------------------------------------------------------------------------
def fit_method(name, X, y, clean, family):
    """Chooses the models and fits `name`, both on x, y only."""
    models = best_per_family(X, y, family)
    predict = METHODS[name](X, y, clean, models)
    predict.models = models
    return predict


def expanding_validation(X: pd.DataFrame, y: pd.Series, clean: pd.DataFrame,
                         family: dict[str, str]) -> pd.DataFrame:
    """Forecast each validation winter with a meta model fitted on earlier winters only."""
    year = X.index.get_level_values("target_year")
    winters = sorted(year.unique())
    if len(winters) <= MIN_WINTERS:
        raise ValueError(f"need more than {MIN_WINTERS} validation winters")
    out = []
    for winter in winters[MIN_WINTERS:]:
        past, now = year < winter, year == winter
        out.append(pd.DataFrame(
            {name: fit_method(name, X[past], y[past], clean, family)(X[now]) for name in METHODS},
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


# ----------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------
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

    family = families(a.validation)
    combined = expanding_validation(X, y, clean, family)
    val_scores = score(combined.join(X), y, clean)
    selected = val_scores.loc[val_scores.index.isin(LEARNERS), "mae_cm"].idxmin()
    final = fit_method(selected, X, y, clean, family)     # fitted on all validation winters
    weights = getattr(final, "weights", None)
    print("validation (each winter forecast from earlier winters):\n" + val_scores.to_string())
    print(f"\nselected on validation: {selected}\ninputs: {final.models}")

    run = cm.new_run_dir(cm.OUT_DIR, "meta")
    val_scores.to_csv(run / "validation_scores.csv")

    if a.test:
        test_forecasts = load(a.test)[final.models]
        t_scores = score(test_forecasts.assign(**{"Meta": final(test_forecasts)}), truth(test_forecasts, clean), clean)
        t_scores.to_csv(run / "test_scores.csv")
        print("\ntest:\n" + t_scores.to_string())

    if a.forecast:
        new_forecasts = load(a.forecast)[final.models]
        dates = new_forecasts.index.get_level_values("date")
        out = pd.DataFrame({"date": dates, "y_pred": final(new_forecasts), "model": "Meta"})
        cm.write_january_csv(out, "Meta", run / "january.csv", a.year)
        print("\nJanuary forecast written")

    (run / "run.json").write_text(json.dumps(
        {"selected": selected, "weights": weights, "inputs": final.models,
         "validation": [r.name for r in a.validation], "test": [r.name for r in a.test or []],
         "forecast": [r.name for r in a.forecast or []]}, indent=2))
    print(f"written to {run}")


if __name__ == "__main__":
    main()
