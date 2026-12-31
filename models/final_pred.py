"""Final January forecast with any model from the project's modeling files.

    preds = run_final(clean, neural_cfg, "LightGBM")
    preds = run_final(clean, neural_cfg, "auto", validation=[stat_run, ml_run, neural_run])

Names: the models in statistical.py and classical_ml.py, "Chronos-3", the neural_backtest
models, "Ensemble", "Meta" (stacking) and "auto" (lowest validation MAE).
All forecasts start on 30 December, like the backtests.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from models import classical_ml as cm
from utils import viz


def _neural_names():
    from models import neural_backtest as nbt
    return ["Chronos-3", *nbt.NEURAL_MODELS, "Ensemble"]


def _forecast(clean, cfg, names: list[str], year: int) -> pd.DataFrame:
    """Forecasts of January `year` for the named base models, one family at a time."""
    from models import statistical as st

    issue = cm.submission_issue_date(clean, year)
    frames = []

    stat = [n for n in names if n in st.MODELS]
    if stat:
        frames.append(st.fold(clean, cm.forecast_cases({year: issue})))

    classical = [n for n in names if n in cm.MODEL_NAMES]
    if classical:
        frames.append(cm.fit_predict(clean, issue, year, classical, cm.FEATURES))

    other = [n for n in names if n not in stat + classical]
    if other:
        unknown = set(other) - set(_neural_names())
        if unknown:
            raise ValueError(f"unknown model(s): {sorted(unknown)}")
        from models import neural_backtest as nbt
        needed = (nbt.NEURAL_MODELS if "Ensemble" in other
                  else tuple(n for n in other if n in nbt.NEURAL_MODELS))
        frames.append(nbt.fold(clean, cfg, year, "january", nbt.load_chronos(cfg), models=needed))

    preds = pd.concat(frames, ignore_index=True)
    preds = preds[preds["model"].isin(names)].reset_index(drop=True)
    missing = set(names) - set(preds["model"])
    if missing:
        raise ValueError(f"no forecast produced for {sorted(missing)}")
    return preds


def _validation_data(clean, runs):
    """Forecasts and truth of the winter validation runs (no test winters allowed)."""
    from models import meta_learner as ml

    if not runs:
        raise ValueError("'auto' and 'Meta' need the winter validation run folders")
    X = ml.load(runs)
    y = ml.truth(X, clean)
    X, y = X[y.notna()], y[y.notna()]
    if X.index.get_level_values("target_year").max() > cm.WINTER_TUNE_YEARS.stop - 1:
        raise ValueError("the validation runs contain test winters")
    return X, y


def best_model(clean, runs) -> str:
    """The base model with the lowest MAE on the validation winters."""
    X, y = _validation_data(clean, runs)
    mae = X.sub(y, axis=0).abs().mean().sort_values()
    print("validation MAE (cm):\n" + mae.round(2).to_string())
    return str(mae.index[0])


def _meta(clean, cfg, runs, year):
    from models import meta_learner as ml

    X, y = _validation_data(clean, runs)
    family = ml.families(runs)
    combined = ml.expanding_validation(X, y, clean, family)
    scores = ml.score(combined.join(X), y, clean)
    method = scores.loc[scores.index.isin(ml.LEARNERS), "mae_cm"].idxmin()
    final = ml.fit_method(method, X, y, clean, family)
    print(f"meta learner: {method}, inputs: {final.models}")

    base = _forecast(clean, cfg, final.models, year)
    for col in ("issue_date", "date"):
        base[col] = pd.to_datetime(base[col]).astype("datetime64[ns]")
    wide = base.pivot(index=ml.KEY, columns="model", values="y_pred")
    return wide.index.to_frame(index=False).assign(
        model="Meta", model_class="meta", y_pred=final(wide))


def run_final(clean: pd.DataFrame, cfg, model: str, year: int = viz.TARGET_YEAR,
              validation: list[Path] | None = None) -> pd.DataFrame:
    """31 January forecasts of one model in the project's usual prediction format."""
    if model == "auto":
        model = best_model(clean, validation)
    if model == "Meta":
        preds = _meta(clean, cfg, validation, year)
    else:
        preds = _forecast(clean, cfg, [model], year)
    cases = cm.forecast_cases({year: cm.submission_issue_date(clean, year)})
    return cm.check_run(preds, [year], [model], cases)
