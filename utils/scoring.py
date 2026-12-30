"""Forecast metrics for the Kienstock water level: error, percentage, hydrological
efficiency (NSE, KGE), skill scores, event detection and summary reports.

Usage
-----
This file is a library module: it is imported, not run. From the repository root::

    uv sync --locked
    uv run --locked pytest tests/test_scoring.py -v
"""
from __future__ import annotations

# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _valid_pair(y_true: pd.Series, y_pred: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Align two Series on their index and drop rows where either value is NaN or inf."""
    yt, yp = y_true.align(y_pred, join="inner")
    yt = yt.astype("float64")
    yp = yp.astype("float64")
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


# ----------------------------------------------------------------------------
# Core error and percentage metrics
# ----------------------------------------------------------------------------
def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean Absolute Error (cm). Primary symmetric scale error."""
    yt, yp = _valid_pair(y_true, y_pred)
    return float(np.abs(yt - yp).mean()) if len(yt) else np.nan


def mse(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean Squared Error (cm²)."""
    yt, yp = _valid_pair(y_true, y_pred)
    return float(((yt - yp) ** 2).mean()) if len(yt) else np.nan


def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Root Mean Squared Error (cm). Penalizes large errors (flood peaks) heavily."""
    return float(np.sqrt(mse(y_true, y_pred)))


def bias(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean Bias Error (cm): mean(y_pred - y_true). Positive = over-predicting water level."""
    yt, yp = _valid_pair(y_true, y_pred)
    return float((yp - yt).mean()) if len(yt) else np.nan


def mape(y_true: pd.Series, y_pred: pd.Series, min_level_cm: float = 1.0) -> float:
    """Mean Absolute Percentage Error (%).

    Note: Unstable when gauge readings approach 0 cm; prefer `wmape` for gauges whose
    Pegelnullpunkt sits near low-water level. Days below `min_level_cm` are excluded.
    """
    yt, yp = _valid_pair(y_true, y_pred)
    mask = yt.abs() >= min_level_cm
    if not mask.any():
        return np.nan
    return float(((yt[mask] - yp[mask]).abs() / yt[mask].abs()).mean() * 100.0)


def wmape(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Weighted Mean Absolute Percentage Error (%): sum(|y_true - y_pred|) / sum(|y_true|) * 100.

    Preferred over MAPE in hydrology because low-water days do not blow up the denominator.
    """
    yt, yp = _valid_pair(y_true, y_pred)
    denom = yt.abs().sum()
    if len(yt) == 0 or denom == 0.0:
        return np.nan
    return float((yt - yp).abs().sum() / denom * 100.0)


def smape(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Symmetric Mean Absolute Percentage Error (%). Bounded in [0, 200]."""
    yt, yp = _valid_pair(y_true, y_pred)
    denom = yt.abs() + yp.abs()
    mask = denom > 0.0
    if not mask.any():
        return np.nan
    return float((2.0 * (yt[mask] - yp[mask]).abs() / denom[mask]).mean() * 100.0)


# ----------------------------------------------------------------------------
# Hydrological efficiency metrics
# ----------------------------------------------------------------------------
def nse(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Nash-Sutcliffe Efficiency (NSE).

    Range: (-inf, 1.0].
      - 1.0 : perfect prediction
      - 0.0 : same squared error as predicting the sample mean of y_true
      - < 0 : worse than predicting the sample mean
    """
    yt, yp = _valid_pair(y_true, y_pred)
    denom = ((yt - yt.mean()) ** 2).sum()
    if len(yt) < 2 or denom == 0.0:
        return np.nan
    return float(1.0 - ((yt - yp) ** 2).sum() / denom)


def log_nse(y_true: pd.Series, y_pred: pd.Series, offset_cm: float = 10.0) -> float:
    """Log-transformed Nash-Sutcliffe Efficiency (log-NSE).

    Compresses flood peaks and emphasizes low-flow / baseflow accuracy (critical for
    Danube navigation depth). `offset_cm` prevents log(<= 0) near datum zero.
    """
    yt, yp = _valid_pair(y_true, y_pred)
    valid = (yt + offset_cm > 0) & (yp + offset_cm > 0)
    yt_log = np.log(yt[valid] + offset_cm)
    yp_log = np.log(yp[valid] + offset_cm)
    denom = ((yt_log - yt_log.mean()) ** 2).sum()
    if len(yt_log) < 2 or denom == 0.0:
        return np.nan
    return float(1.0 - ((yt_log - yp_log) ** 2).sum() / denom)


def kge_components(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Kling-Gupta Efficiency (KGE, 2009) and its three diagnostic components:
      - r     : Pearson linear correlation (timing & phase agreement, ideal = 1.0)
      - alpha : std(y_pred) / std(y_true) (variability / spread ratio, ideal = 1.0)
      - beta  : mean(y_pred) / mean(y_true) (volume / mean level bias, ideal = 1.0)
      - kge   : 1 - sqrt((r - 1)² + (alpha - 1)² + (beta - 1)²), range (-inf, 1.0]
    """
    yt, yp = _valid_pair(y_true, y_pred)
    if len(yt) < 2 or yt.std(ddof=1) == 0.0 or yt.mean() == 0.0:
        return {"kge": np.nan, "r": np.nan, "alpha": np.nan, "beta": np.nan}

    r = float(yt.corr(yp))
    alpha = float(yp.std(ddof=1) / yt.std(ddof=1))
    beta = float(yp.mean() / yt.mean())
    kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return {"kge": kge, "r": r, "alpha": alpha, "beta": beta}


def kge(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Kling-Gupta Efficiency (KGE). Modern hydrology standard balancing r, alpha, beta."""
    return kge_components(y_true, y_pred)["kge"]


# ----------------------------------------------------------------------------
# Domain-specific and Kienstock scoring
# ----------------------------------------------------------------------------
def skill_score(
    y_true: pd.Series,
    y_pred: pd.Series,
    y_ref: pd.Series,
    metric_fn=rmse,
) -> float:
    """Skill score relative to a reference baseline (e.g., climatology or persistence).

    SS = 1 - metric(y_true, y_pred) / metric(y_true, y_ref).
      - > 0 : model beats the baseline (1.0 = perfect)
      -   0 : model ties the baseline
      - < 0 : model is worse than the naive baseline
    """
    common_idx = y_true.index.intersection(y_pred.index).intersection(y_ref.index)
    yt = y_true.loc[common_idx]
    yp = y_pred.loc[common_idx]
    yr = y_ref.loc[common_idx]
    valid = yt.notna() & yp.notna() & yr.notna()
    yt, yp, yr = yt[valid], yp[valid], yr[valid]

    ref_err = metric_fn(yt, yr)
    if len(yt) == 0 or np.isnan(ref_err) or ref_err == 0.0:
        return np.nan
    return float(1.0 - metric_fn(yt, yp) / ref_err)


def threshold_event_scores(
    y_true: pd.Series,
    y_pred: pd.Series,
    threshold_cm: float,
    below: bool = True,
) -> dict[str, float]:
    """Categorical event detection metrics for critical river thresholds (e.g., Danube
    RNW low-water navigation depth if `below=True`, or HSW high-water warning if `below=False`).

    Returns POD (hit rate), FAR (false alarm ratio), CSI (critical success index), and Frequency Bias.
    """
    yt, yp = _valid_pair(y_true, y_pred)
    if len(yt) == 0:
        return {"pod": np.nan, "far": np.nan, "csi": np.nan, "freq_bias": np.nan, "n_events": 0}

    obs_event = (yt <= threshold_cm) if below else (yt >= threshold_cm)
    pred_event = (yp <= threshold_cm) if below else (yp >= threshold_cm)

    hits = int((obs_event & pred_event).sum())
    misses = int((obs_event & ~pred_event).sum())
    false_alarms = int((~obs_event & pred_event).sum())

    pod = hits / (hits + misses) if (hits + misses) > 0 else np.nan
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else np.nan
    csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else np.nan
    freq_bias = (hits + false_alarms) / (hits + misses) if (hits + misses) > 0 else np.nan

    return {
        "pod": float(pod),
        "far": float(far),
        "csi": float(csi),
        "freq_bias": float(freq_bias),
        "n_events": int(obs_event.sum()),
    }


def flood_peak_error(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Evaluate how accurately the forecast captures the maximum water level in a window
    (e.g., `jan_max` or peak day within a 30-day forecast trajectory).

    Returns:
      - peak_err_cm   : max(y_pred) - max(y_true) in cm (negative = under-predicts peak)
      - peak_err_pct  : percentage error on the peak level
      - peak_lag_days : (date of pred peak - date of true peak) in days (DatetimeIndex only)
    """
    yt, yp = _valid_pair(y_true, y_pred)
    if len(yt) == 0:
        return {"peak_err_cm": np.nan, "peak_err_pct": np.nan, "peak_lag_days": np.nan}

    true_max = float(yt.max())
    pred_max = float(yp.max())
    err_cm = pred_max - true_max
    err_pct = (err_cm / abs(true_max) * 100.0) if true_max != 0.0 else np.nan

    lag_days = np.nan
    if isinstance(yt.index, pd.DatetimeIndex):
        lag_days = float((yp.idxmax() - yt.idxmax()).days)

    return {
        "peak_err_cm": err_cm,
        "peak_err_pct": float(err_pct),
        "peak_lag_days": lag_days,
    }


# ----------------------------------------------------------------------------
# Summary reports (overall, flow regimes, lead time)
# ----------------------------------------------------------------------------
def evaluate_forecast(
    y_true: pd.Series,
    y_pred: pd.Series,
    y_clim: pd.Series | None = None,
    y_pers: pd.Series | None = None,
    exclude_dates: pd.DatetimeIndex | None = None,
) -> pd.Series:
    """Compute a complete hydrology evaluation summary for one forecast series.

    Target days listed in `exclude_dates` are left out of every metric, including the
    skill scores. For a MultiIndex, the dates are taken from the "ds" level.
    """
    if exclude_dates is not None:
        idx = y_true.index
        dates = idx.get_level_values("ds") if isinstance(idx, pd.MultiIndex) else idx
        y_true = y_true[~dates.isin(exclude_dates)]

    yt, yp = _valid_pair(y_true, y_pred)
    kge_parts = kge_components(yt, yp)

    out: dict[str, float] = {
        "n": float(len(yt)),
        "mae_cm": mae(yt, yp),
        "rmse_cm": rmse(yt, yp),
        "bias_cm": bias(yt, yp),
        "mape_pct": mape(yt, yp),
        "wmape_pct": wmape(yt, yp),
        "smape_pct": smape(yt, yp),
        "nse": nse(yt, yp),
        "log_nse": log_nse(yt, yp),
        "kge": kge_parts["kge"],
        "kge_r": kge_parts["r"],
        "kge_alpha": kge_parts["alpha"],
        "kge_beta": kge_parts["beta"],
    }
    if y_clim is not None:
        out["ss_clim_rmse"] = skill_score(yt, yp, y_clim, metric_fn=rmse)
        out["ss_clim_mae"] = skill_score(yt, yp, y_clim, metric_fn=mae)
    if y_pers is not None:
        out["ss_pers_rmse"] = skill_score(yt, yp, y_pers, metric_fn=rmse)
        out["ss_pers_mae"] = skill_score(yt, yp, y_pers, metric_fn=mae)
    return pd.Series(out)


def load_anomaly_dates(path) -> pd.DatetimeIndex:
    """Dates flagged by anomaly_autoencoder.py (column `is_anomaly`)."""
    flags = pd.read_parquet(path, columns=["is_anomaly"])
    return pd.DatetimeIndex(flags.index[flags["is_anomaly"]])


def evaluate_with_and_without_anomalies(
    y_true: pd.Series,
    predictions: dict[str, pd.Series],
    anomaly_dates: pd.DatetimeIndex,
    y_clim: pd.Series | None = None,
    y_pers: pd.Series | None = None,
) -> pd.DataFrame:
    """Score every model twice: on all days, and on all days except the anomalies."""
    rows = {}
    for name, y_pred in predictions.items():
        for subset, excluded in (("all", None), ("no_anomalies", anomaly_dates)):
            rows[(name, subset)] = evaluate_forecast(
                y_true, y_pred, y_clim=y_clim, y_pers=y_pers, exclude_dates=excluded
            )
    out = pd.DataFrame(rows).T
    out.index.names = ["model", "subset"]
    return out


def evaluate_by_regime(
    y_true: pd.Series,
    y_pred: pd.Series,
    low_q: float = 0.10,
    high_q: float = 0.90,
) -> pd.DataFrame:
    """Break down MAE, RMSE, Bias, and wMAPE across low-water, normal, and high-water regimes."""
    yt, yp = _valid_pair(y_true, y_pred)
    q_lo, q_hi = yt.quantile(low_q), yt.quantile(high_q)

    regimes = {
        f"low (<= P{int(low_q * 100)}: {q_lo:.0f} cm)": yt <= q_lo,
        f"normal (P{int(low_q * 100)}–P{int(high_q * 100)})": (yt > q_lo) & (yt < q_hi),
        f"high (>= P{int(high_q * 100)}: {q_hi:.0f} cm)": yt >= q_hi,
    }
    rows = {}
    for label, mask in regimes.items():
        rows[label] = {
            "n": int(mask.sum()),
            "mae_cm": mae(yt[mask], yp[mask]),
            "rmse_cm": rmse(yt[mask], yp[mask]),
            "bias_cm": bias(yt[mask], yp[mask]),
            "wmape_pct": wmape(yt[mask], yp[mask]),
        }
    return pd.DataFrame(rows).T


def evaluate_by_horizon(
    df: pd.DataFrame,
    true_col: str = "level_cm",
    pred_col: str = "pred_cm",
    horizon_col: str = "horizon_days",
    clim_col: str | None = "clim_cm",
) -> pd.DataFrame:
    """Evaluate forecast skill decay as a function of `horizon_days` (e.g., day 1 .. day 60)."""
    rows = []
    for h, g in df.groupby(horizon_col):
        res = evaluate_forecast(
            g[true_col],
            g[pred_col],
            y_clim=g[clim_col] if clim_col and clim_col in g else None,
        )
        res["horizon_days"] = h
        rows.append(res)
    return pd.DataFrame(rows).set_index("horizon_days")
