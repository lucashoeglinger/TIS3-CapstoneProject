"""One final forecast from all the data, with any registered model.

    pred = run_final(train_df, val_df, test_df, cfg, meta, model="sarimax")

Every model returns: ds, cutoff, unique_id and one column per quantile.
Train, val and test are all used as history. The forecast starts after the last date.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from models.neural import AE_COL, WEATHER_COLS, Chronos3Pipeline, _use_cuda, token

logger = logging.getLogger(__name__)
REGISTRY: dict[str, type] = {}


def register(name):
    def wrap(cls):
        REGISTRY[name] = cls
        return cls
    return wrap


class Forecaster:
    """Base class. Implement predict(); implement fit() if the model trains once."""

    def __init__(self, cfg):
        self.cfg = cfg

    def fit(self, history: pd.DataFrame) -> None:
        """Called once, with all the data."""

    def predict(self, ctx: pd.DataFrame) -> np.ndarray:
        """Return an array of shape (horizon, n_quantiles)."""
        raise NotImplementedError


# ----------------------------------------------------------------------------
# Foundation
# ----------------------------------------------------------------------------
@register("chronos")
class Chronos(Forecaster):
    def predict(self, ctx):
        import torch

        cfg = self.cfg
        cuda = _use_cuda(cfg)
        pipe = Chronos3Pipeline.from_pretrained(
            cfg.chronos_id,
            device_map=cfg.device if cuda else "cpu",
            dtype=torch.bfloat16 if cuda else torch.float32,
            token=token,
        )
        cols = ["ds", "level"]
        if cfg.use_weather and cfg.use_weather_in_chronos:
            cols.extend(WEATHER_COLS)
        if cfg.use_ae and cfg.use_ae_in_chronos and AE_COL in ctx.columns:
            cols.append(AE_COL)
        pred = pipe.predict_df(
            ctx[cols].assign(unique_id="final"),
            prediction_length=cfg.horizon,
            quantile_levels=list(cfg.quantiles),
            id_column="unique_id",
            timestamp_column="ds",
            target="level",
        )
        return pred.sort_values("ds")[[str(q) for q in cfg.quantiles]].to_numpy(float)


# ----------------------------------------------------------------------------
# Statistical
# ----------------------------------------------------------------------------
@register("sarimax")
class Sarimax(Forecaster):
    order = (2, 1, 2)
    max_history = 1000

    def predict(self, ctx):
        from scipy.stats import norm
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        y = ctx["level"].to_numpy(float)[-self.max_history:]
        res = SARIMAX(y, order=self.order).fit(disp=False)  # fit on the latest max_history rows
        fc = res.get_forecast(self.cfg.horizon)
        mean, se = np.asarray(fc.predicted_mean), np.asarray(fc.se_mean)
        return mean[:, None] + se[:, None] * norm.ppf(self.cfg.quantiles)[None, :]


# ----------------------------------------------------------------------------
# Shared windowing for ML / neural
# ----------------------------------------------------------------------------
def _clean(df):
    return df["level"].astype(float).ffill().to_numpy()


def _windows(y, lags, horizon):
    """Inputs and targets are relative to the last observed value."""
    X, Y = [], []
    for t in range(lags, len(y) - horizon + 1):
        x, target = y[t - lags:t], y[t:t + horizon]
        if np.isfinite(x).all() and np.isfinite(target).all():
            X.append(x - x[-1])
            Y.append(target - x[-1])
    if not X:
        raise ValueError("Not enough history to build training windows.")
    return np.array(X, np.float32), np.array(Y, np.float32)


# ----------------------------------------------------------------------------
# Machine learning
# ----------------------------------------------------------------------------
@register("gbm")
class GradientBoosting(Forecaster):
    lags = 30

    def fit(self, history):
        from sklearn.ensemble import HistGradientBoostingRegressor

        X, Y = _windows(_clean(history), self.lags, self.cfg.horizon)
        h = self.cfg.horizon
        steps = np.tile(np.arange(h), len(X))
        Xl = np.column_stack([np.repeat(X, h, axis=0), steps])
        self.models = [
            HistGradientBoostingRegressor(loss="quantile", quantile=q, random_state=0)
            .fit(Xl, Y.ravel())
            for q in self.cfg.quantiles
        ]

    def predict(self, ctx):
        y = _clean(ctx)[-self.lags:]
        h = self.cfg.horizon
        X = np.column_stack([np.tile(y - y[-1], (h, 1)), np.arange(h)])
        return y[-1] + np.column_stack([m.predict(X) for m in self.models])


# ----------------------------------------------------------------------------
# Neural
# ----------------------------------------------------------------------------
@register("mlp")
class MLP(Forecaster):
    lags = 60
    epochs = 200

    def fit(self, history):
        import torch
        from torch import nn

        torch.manual_seed(0)
        X, Y = _windows(_clean(history), self.lags, self.cfg.horizon)
        self.scale = float(X.std()) or 1.0
        X, Y = torch.from_numpy(X / self.scale), torch.from_numpy(Y / self.scale)
        q = torch.tensor(list(self.cfg.quantiles), dtype=torch.float32)
        h, nq = self.cfg.horizon, len(q)
        self.net = nn.Sequential(
            nn.Linear(self.lags, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, h * nq),
        )
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        for _ in range(self.epochs):
            for idx in torch.randperm(len(X)).split(64):
                err = Y[idx].unsqueeze(-1) - self.net(X[idx]).view(-1, h, nq)
                loss = torch.maximum(q * err, (q - 1) * err).mean()  # pinball
                opt.zero_grad()
                loss.backward()
                opt.step()

    def predict(self, ctx):
        import torch

        y = _clean(ctx)[-self.lags:]
        x = torch.tensor((y - y[-1]) / self.scale, dtype=torch.float32)
        with torch.no_grad():
            out = self.net(x[None]).view(self.cfg.horizon, -1).numpy()
        return y[-1] + out * self.scale


# ----------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------
def run_final(train_df, val_df, test_df, cfg, meta, model: str = "chronos") -> pd.DataFrame:
    if model not in REGISTRY:
        raise ValueError(f"Unknown model {model!r}. Choose from: {list(REGISTRY)}")

    t0 = time.perf_counter()
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full_df = full_df.sort_values("ds").reset_index(drop=True)

    forecaster = REGISTRY[model](cfg)
    forecaster.fit(full_df.copy())
    values = np.sort(forecaster.predict(full_df.copy()), axis=1)  # no quantile crossing

    cols = [str(q) for q in cfg.quantiles]
    if values.shape != (cfg.horizon, len(cols)) or not np.isfinite(values).all():
        raise ValueError(f"{model} returned an invalid forecast.")

    cutoff = full_df["ds"].iloc[-1]
    step = full_df["ds"].diff().median()  # assumes a regular time step
    pred = pd.DataFrame(values, columns=cols)
    pred["ds"] = pd.DatetimeIndex([cutoff + step * i for i in range(1, cfg.horizon + 1)]).as_unit("ns")
    pred["cutoff"] = cutoff
    pred["unique_id"] = meta.series_id
    logger.info("%s finished in %.1fs", model, time.perf_counter() - t0)
    return pred
