"""January and winter backtests for Chronos-3 and the neural models, with the same folds,
start dates and baselines as models/classical_ml.py.

Usage
-----
There is no command-line interface; call ``backtest`` from Python. From the
repository root (needs Hugging Face access, a GPU is strongly recommended)::

    uv run --locked python -c "
    from pathlib import Path
    from models import neural as nm, neural_backtest as nbt
    from utils import viz
    data = Path('data/processed')
    cfg = nm.Config(data_path=data / 'kienstock_clean.parquet',
                    weather_path=data / 'weather.parquet', input_size=180)
    nbt.backtest(viz.load_processed()['clean'], cfg, list(range(2017, 2027)), 'january')
    "

Use ``'winter'`` instead of ``'january'`` for the winter backtest. Each call writes
``data/predictions/neural_<origins>_<first>_<last>_<timestamp>/predictions.parquet``.

Description
-----------
Each fold only sees data up to its cutoff: scaling and the seasonal normal are
refitted, and each forecast only gets the history up to its start date. The saved
GRU temperature forecast is switched off, because its training period is unknown.
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
from dataclasses import replace
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch
from neuralforecast import NeuralForecast

from models import classical_ml as cm
from models import neural as nm
from utils import viz


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
HORIZON = 32                                     # 30 Dec -> 31 Jan
NEURAL_MODELS = ("DLinear", "TiDE", "PatchTST")  # the ensemble members
EARLY_STOP_DAYS = 730                            # end of each training period


# ----------------------------------------------------------------------------
# Folds and backtest
# ----------------------------------------------------------------------------
def load_chronos(cfg):
    cuda = nm._use_cuda(cfg)
    return nm.Chronos3Pipeline.from_pretrained(
        cfg.chronos_id, device_map=cfg.device if cuda else "cpu",
        dtype=torch.bfloat16 if cuda else torch.float32, token=nm.token)


def fold(clean, cfg, year, origins, pipeline, models=NEURAL_MODELS):
    cases = cm.forecast_cases(cm.run_cases(clean, [year], origins))
    if origins == "winter":
        cutoff = viz.observed_level(clean).loc[:pd.Timestamp(year - 1, 11, 1)].last_valid_index()
    else:
        cutoff = cases[0][1]
    last_origin = max(issue for _, issue, _ in cases)

    raw = pd.read_parquet(cfg.data_path)
    if not isinstance(raw.index, pd.DatetimeIndex):
        raw = raw.set_index(pd.to_datetime(raw["ds"]))
    level = raw[cfg.target_col].sort_index().loc[:last_origin].asfreq("D").ffill().dropna()
    n, n_train = len(level), len(level.loc[:cutoff])

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kienstock_fold.parquet"
        level.rename_axis("ds").reset_index().to_parquet(path, index=False)
        fc = replace(cfg, data_path=path, train_ratio=(n_train + 0.5) / n, val_ratio=0.0,
                     horizon=HORIZON, clim_window_years=None, use_temp_forecast=False,
                     ae_score_path=None)
        parts = nm.load_and_split_data(fc)
    meta = parts[3]
    df = pd.concat(parts[:3], ignore_index=True)
    train = df[df["ds"] <= cutoff]
    normal = nm._smooth_doy_mean(train["level"], train["ds"].dt.dayofyear)

    def rows(dates, issue, model, model_class, values):
        return pd.DataFrame({"date": dates, "issue_date": issue, "target_year": year,
                             "model": model, "model_class": model_class, "y_pred": values})

    out = []
    weather = nm.WEATHER_COLS if cfg.use_weather and cfg.use_weather_in_chronos else []
    for _, issue, dates in cases:
        context = df.loc[df["ds"] <= issue, ["ds", "level", *weather]].assign(unique_id="k")
        pred = pipeline.predict_df(context, prediction_length=HORIZON, quantile_levels=[0.5],
                                   id_column="unique_id", timestamp_column="ds", target="level",
                                   cross_learning=False)
        values = pred.set_index(pd.to_datetime(pred["ds"]))["0.5"].reindex(dates).to_numpy()
        out.append(rows(dates, issue, "Chronos-3", "neural", values))

    for name in models:
        mode = nm._mode_for_model(name, fc)
        data = df.assign(y=(df["level"] - meta.level_mean) / meta.scale) if mode == "change" else df
        futr = nm._futr_cols(fc) if name in nm.FUTR_MODELS else []
        hist = nm._hist_cols(fc) if name in nm.HIST_MODELS else []
        cols = ["unique_id", "ds", "y", *futr, *hist]
        nf = NeuralForecast(models=[nm._build_model(name, fc, meta, mode)], freq="D")
        nf.fit(df=data.loc[data["ds"] <= cutoff, cols], val_size=EARLY_STOP_DAYS)
        for _, issue, dates in cases:
            future = pd.DataFrame({"ds": pd.date_range(issue + pd.Timedelta(days=1), periods=HORIZON)})
            doy = future["ds"].dt.dayofyear
            future["unique_id"] = meta.series_id
            future["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
            future["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
            kwargs = {"futr_df": future[["unique_id", "ds", *futr]]} if futr else {}
            pred = nf.predict(df=data.loc[data["ds"] <= issue, cols], **kwargs).reset_index()
            offset = meta.level_mean if mode == "change" else future["ds"].dt.dayofyear.map(normal).to_numpy()
            values = pred[name].to_numpy() * meta.scale + offset
            series = pd.Series(values, index=pd.DatetimeIndex(future["ds"]))
            out.append(rows(dates, issue, name, "neural", series.reindex(dates).to_numpy()))

    preds = pd.concat(out, ignore_index=True)
    weights = {("Chronos-3" if k == "chronos" else k): w for k, w in cfg.ensemble_weights.items()}
    wide = preds.pivot(index=["issue_date", "date"], columns="model", values="y_pred")
    if set(weights) <= set(wide.columns):
        ens = sum(w * wide[m] for m, w in weights.items()) / sum(weights.values())
        ens = ens.rename("y_pred").reset_index().assign(target_year=year, model="Ensemble",
                                                        model_class="neural")
        preds = pd.concat([preds, ens], ignore_index=True)
    return preds


def backtest(clean, cfg, years, origins="january", pipeline=None):
    """Runs all folds, saves them in a new folder and returns them with baselines and truth.
    The predictions are saved after every fold."""
    pipeline = load_chronos(cfg) if pipeline is None else pipeline
    run = cm.new_run_dir(cm.OUT_DIR, f"neural_{origins}_{years[0]}_{years[-1]}")
    done = []
    for year in years:
        print("fold", year, flush=True)
        done.append(fold(clean, cfg, year, origins, pipeline))
        pd.concat(done, ignore_index=True).to_parquet(run / "predictions.parquet", index=False)
    preds = pd.concat(done, ignore_index=True)
    cm.check_run(preds, years, sorted(preds["model"].unique()), cm.run_cases(clean, years, origins))
    print("written to", run)
    return cm.with_baselines(preds, clean, cm.run_cases(clean, years, origins))
