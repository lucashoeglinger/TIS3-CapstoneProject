"""Rolling-window river level forecasting: Chronos-3 versus NeuralForecast models.

Usage
-----
The default paths are relative (``../data/...``), so run it from a folder one level
below the repository root, for example ``misc/``::

    cd misc
    PYTHONPATH=.. uv run --locked python -m models.neural

Needs access to Hugging Face for ``amazon/chronos-3-large`` (``HF_TOKEN`` in ``.env``,
see ``.env.example``) and, in practice, a CUDA GPU. Also needs
``data/processed/weather.parquet`` and ``kienstock_anomalies.parquet``.
Results are written to ``data/outputs/``.

Experiments and results: misc/notebooks/04-neural-models.ipynb

Description
-----------
Every prediction is a water level in cm, indexed by forecast date. Weather features,
level derivatives and autoencoder scores are treated strictly as historical
(past-only) covariates to prevent leakage.
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
from dataclasses import dataclass, field, replace
import gc
import logging
import os
from pathlib import Path
import time

from chronos import Chronos3Pipeline
from dotenv import load_dotenv
from neuralforecast import NeuralForecast
from neuralforecast.common._scalers import TemporalNorm
from neuralforecast.losses.pytorch import HuberLoss
from neuralforecast.models import DLinear, NBEATS, NHITS, PatchTST, TFT, TiDE
import numpy as np
import pandas as pd
import torch

from utils.scoring import evaluate_with_and_without_anomalies, load_anomaly_dates


# ----------------------------------------------------------------------------
# Environment and logging
# ----------------------------------------------------------------------------
load_dotenv()
token = os.environ.get("HF_TOKEN")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
CALENDAR = ["doy_sin", "doy_cos"]
RAW_WEATHER_NUM = ["tavg", "tmin", "tmax", "prcp", "snow", "wspd"]
ROLLING_WEATHER_NUM = ["prcp_3d", "prcp_7d", "prcp_30d", "tavg_7d", "melt_proxy"]
WEATHER_NUM = RAW_WEATHER_NUM + ROLLING_WEATHER_NUM
WEATHER_FLAGS = [f"{c}_was_missing" for c in RAW_WEATHER_NUM]
WEATHER_COLS = WEATHER_NUM + WEATHER_FLAGS

LEVEL_DERIV_COLS = ["level_diff_1d", "level_diff_3d", "level_diff_7d"]
AE_COL = "ae_score"
TEMP_FCST_COL = "tavg_fcst"

FUTR_MODELS = {"NHITS", "TFT", "TiDE"}
HIST_MODELS = {"NHITS", "TFT", "TiDE"}  # NeuralForecast models supporting hist_exog_list
MODELS = {
    "DLinear": DLinear,
    "NBEATS": NBEATS,
    "NHITS": NHITS,
    "PatchTST": PatchTST,
    "TFT": TFT,
    "TiDE": TiDE,
}

DEFAULT_MODEL_MODES: dict[str, str] = {
    "DLinear": "damped",
    "TiDE": "change",
    "PatchTST": "change",
    "NBEATS": "normal",
    "NHITS": "normal",
    "TFT": "change",
}

DEFAULT_ENSEMBLE_WEIGHTS: dict[str, float] = {
    "chronos": 0.50,
    "DLinear": 0.20,
    "TiDE": 0.15,
    "PatchTST": 0.15,
}


@dataclass(frozen=True)
class Config:
    data_path: Path = Path("../data/processed/kienstock_clean.parquet")
    out_path: Path = Path("../data/outputs/kienstock_eval_summary.csv")
    weather_path: Path = Path("../data/processed/weather.parquet")
    horizon_out_path: Path = Path("../data/outputs/kienstock_horizon_summary.csv")
    anomaly_path: Path = Path("../data/processed/kienstock_anomalies.parquet")
    # Optional precomputed CAUSAL autoencoder score parquet (columns: ds, ae_score)
    ae_score_path: Path | None = None
    use_ae: bool = True
    use_ae_in_chronos: bool = True
    # Optional causal AE-gated nudge on forecast (keep 0.0 for unbiased benchmarking; tune on val_df)
    ae_nudge_alpha: float = 0.0
    ae_nudge_threshold: float = 2.0
    ae_nudge_tau: float = 5.0  # exponential decay in days

    target_col: str = "level_cm"
    eval_horizons: tuple[int, ...] = (1, 3, 7, 14, 30)
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    horizon: int = 30
    step_size: int = 30
    input_size: int = 90
    max_steps: int = 5000
    val_check_steps: int = 100
    early_stop_patience_steps: int = 5
    batch_size: int = 32
    windows_batch_size: int = 256
    learning_rate: float = 1e-3
    precision: str = "32-true"
    chronos_id: str = "amazon/chronos-3-large"
    chronos_batch_size: int = 32
    device: str = "cuda"
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    nf_models: tuple[str, ...] = tuple(MODELS)
    use_weather: bool = True
    use_weather_in_chronos: bool = True
    use_level_derivs: bool = True
    # Trailing window (in years) for adaptive, leak-free seasonal climatology.
    # Set to None to use the static training-only climatology.
    clim_window_years: int | None = 5
    # Default mode for any model not overridden in `model_modes`
    target_mode: str = "change"
    # Optional per-model target_mode overrides (set to {} to force `target_mode` for all models)
    model_modes: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODEL_MODES))
    # Ensemble weights over ("chronos" + NeuralForecast model names); automatically renormalized
    ensemble_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_ENSEMBLE_WEIGHTS))
    # Optional scenario adjustments of the Chronos forecast. Keep them off when benchmarking.
    nudge_note: str = ""
    nudge_amp: float = 0.0  # cm, added to the level
    nudge_peak: int = 15
    nudge_sigma: float = 5.0
    bedrock_id: str = "us.anthropic.claude-opus-5-5"
    aws_region: str = "eu-central-1"
    use_temp_forecast: bool = False
    temp_model_path: Path | None = None
    temp_fcst_col: str = "tavg"


@dataclass(frozen=True)
class DatasetMetadata:
    series_id: str
    scale: float  # std of the training anomaly in cm
    phi: float    # lag-1 autocorrelation of the training anomaly
    level_mean: float  # mean training level in cm
    weather_means: dict[str, float]
    weather_stds: dict[str, float]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _use_cuda(cfg: Config) -> bool:
    return cfg.device.startswith("cuda") and torch.cuda.is_available()


def _mode_for_model(name: str, cfg: Config) -> str:
    return cfg.model_modes.get(name, cfg.target_mode)


def _hist_cols(cfg: Config) -> list[str]:
    cols: list[str] = []
    if cfg.use_weather:
        cols.extend(WEATHER_COLS)
    if cfg.use_level_derivs:
        cols.extend(LEVEL_DERIV_COLS)
    if cfg.use_ae and cfg.ae_score_path is not None:
        cols.append(AE_COL)
    return cols


def _robust_log_z(score: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Log + median/MAD standardization using the validation reference distribution."""
    eps = 1e-12
    ref_valid = reference[~np.isnan(reference)]
    if len(ref_valid) == 0:
        return np.zeros_like(score, dtype=float)
    ref = np.log(np.maximum(ref_valid, 0.0) + eps)
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826 + eps
    return (np.log(np.maximum(score, 0.0) + eps) - med) / mad


def _load_ae_causal_score(cfg: Config, target_index: pd.DatetimeIndex, train_end: int, val_end: int) -> np.ndarray:
    """Loads precomputed CAUSAL AE score, aligns to target_index, and scales on val_df only."""
    p = Path(cfg.ae_score_path)
    a = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    if isinstance(a.index, pd.DatetimeIndex):
        a = a.rename_axis("ds").reset_index()
    a = a.set_index(pd.to_datetime(a["ds"])).sort_index()
    a.index = a.index.as_unit("ns")
    if AE_COL not in a.columns:
        raise ValueError(f"AE score file {p} is missing column '{AE_COL}'")

    raw = a[AE_COL].reindex(target_index).to_numpy(dtype=float)
    logz = _robust_log_z(raw, raw[train_end:val_end])
    return np.nan_to_num(logz, nan=0.0)


def _smooth_doy_mean(series_level: pd.Series, series_doy: pd.Series) -> pd.Series:
    """Circular 31-day smoothed day-of-year mean."""
    by_day = series_level.groupby(series_doy).mean().reindex(range(1, 367)).interpolate()
    by_day = by_day.bfill().ffill()
    wrapped = pd.concat([by_day.iloc[-15:], by_day, by_day.iloc[:15]])
    return wrapped.rolling(31, center=True, min_periods=1).mean().iloc[15:-15]


def _futr_cols(cfg: Config) -> list[str]:
    cols = list(CALENDAR)
    if cfg.use_temp_forecast and cfg.temp_model_path is not None:
        cols.append(TEMP_FCST_COL)
    return cols


def _build_temp_forecast_col(
    df: pd.DataFrame,
    raw_weather: pd.DataFrame,
    cfg: Config,
    train_end: int,
) -> np.ndarray:
    """Rolling temperature forecasts. Each block only gets the temperatures before it."""
    from smn_weather_prediction import predict_neural

    target_idx = pd.DatetimeIndex(df["ds"])
    inp = pd.DataFrame({
        "unique_id": df["unique_id"].to_numpy(),
        "ds": target_idx,
        "y": raw_weather["tavg"].to_numpy(dtype=float),
    })

    # Silence PyTorch Lightning "Predicting" progress bar and INFO logs
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

    min_hist = 365  # GRU input_size=365
    # Line the blocks up with the river test cutoffs (no leak)
    start = min_hist + (len(inp) - min_hist) % cfg.horizon

        # One series per block: its last 365 days, named after the block
    blocks = pd.concat(
        [inp.iloc[pos - min_hist:pos].assign(unique_id=f"{pos:07d}")
         for pos in range(start, len(inp), cfg.horizon)],
        ignore_index=True,
    )
    logger.info("Temp forecast: %d blocks in one call", blocks["unique_id"].nunique())

    pred = predict_neural(None, str(cfg.temp_model_path), level=None, df=blocks).reset_index()
    non_meta = [c for c in pred.columns if c not in {"unique_id", "ds", "index"}]
    col = cfg.temp_fcst_col if cfg.temp_fcst_col in pred.columns else non_meta[0]
    fc = (pred.sort_values(["unique_id", "ds"])
          .groupby("unique_id").head(cfg.horizon)[["ds", col]]
          .rename(columns={col: "yhat"}))
    fc["ds"] = pd.to_datetime(fc["ds"]).dt.as_unit("ns")
    s = fc.drop_duplicates(subset=["ds"], keep="last").set_index("ds")["yhat"].astype(float)

    logger.info(
        "Temp forecast (rolling): %d rows (%s to %s), overlap with df: %d / %d",
        len(s), s.index.min(), s.index.max(), len(s.index.intersection(target_idx)), len(target_idx),
    )

    aligned = s.reindex(target_idx).ffill().bfill().fillna(0.0)

    # Scale on training slice only
    m = float(aligned.iloc[:train_end].mean())
    std = float(aligned.iloc[:train_end].std())
    if std == 0.0 or np.isnan(std):
        std = 1.0
    return np.nan_to_num(((aligned - m) / std).to_numpy(), nan=0.0)


# ----------------------------------------------------------------------------
# Data loading and splitting
# ----------------------------------------------------------------------------
def _compute_climatology(df: pd.DataFrame, train_end: int, clim_window_years: int | None) -> pd.Series:
    """Leak-free seasonal climatology."""
    doy = df["ds"].dt.dayofyear
    base_smooth = _smooth_doy_mean(df["level"].iloc[:train_end], doy.iloc[:train_end])
    if clim_window_years is None:
        return doy.map(base_smooth)

    clim = pd.Series(index=df.index, dtype=float)
    clim.iloc[:train_end] = doy.iloc[:train_end].map(base_smooth)

    window_days = int(round(clim_window_years * 365.25))
    eval_part = df.iloc[train_end:]
    for year, grp in eval_part.groupby(eval_part["ds"].dt.year):
        cutoff_date = pd.Timestamp(year=year, month=1, day=1)
        start_date = cutoff_date - pd.Timedelta(days=window_days)
        hist = df[(df["ds"] >= start_date) & (df["ds"] < cutoff_date)]
        if len(hist) < 365:
            smooth = base_smooth
        else:
            smooth = _smooth_doy_mean(hist["level"], hist["ds"].dt.dayofyear)
        clim.loc[grp.index] = doy.loc[grp.index].map(smooth)

    return clim


def _load_weather(cfg: Config, target_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Loads weather, aligns to target daily index, adds past-only rolling features, no NaNs."""
    w = pd.read_parquet(cfg.weather_path)
    if isinstance(w.index, pd.DatetimeIndex):
        w = w.rename_axis("ds").reset_index()
    w = w.set_index(pd.to_datetime(w["ds"])).sort_index()
    w.index = w.index.as_unit("ns")

    required_cols = RAW_WEATHER_NUM + WEATHER_FLAGS
    missing_cols = [c for c in required_cols if c not in w.columns]
    if missing_cols:
        raise ValueError(f"Weather file is missing expected columns: {missing_cols}")

    w = w[required_cols].reindex(target_index)

    for flag in WEATHER_FLAGS:
        w[flag] = w[flag].fillna(1.0).astype(float)

    for col in RAW_WEATHER_NUM:
        still_na = w[col].isna()
        if still_na.any():
            w[f"{col}_was_missing"] = np.where(still_na, 1.0, w[f"{col}_was_missing"])
            w[col] = w[col].ffill().fillna(0.0)
        w[col] = w[col].astype(float)

    # Strictly backward-looking rolling features (default center=False -> no future peek)
    w["prcp_3d"] = w["prcp"].rolling(3, min_periods=1).sum()
    w["prcp_7d"] = w["prcp"].rolling(7, min_periods=1).sum()
    w["prcp_30d"] = w["prcp"].rolling(30, min_periods=1).sum()
    w["tavg_7d"] = w["tavg"].rolling(7, min_periods=1).mean()
    # Simple snowmelt proxy: positive temperature * trailing 7-day average snowpack
    w["melt_proxy"] = w["tavg"].clip(lower=0.0) * w["snow"].rolling(7, min_periods=1).mean()

    return w[WEATHER_COLS]


def load_and_split_data(cfg: Config):
    """Daily grid, adaptive leak-free climatology & training-only weather/derivative/AE scaling."""
    raw = pd.read_parquet(cfg.data_path)
    if isinstance(raw.index, pd.DatetimeIndex):
        raw = raw.rename_axis("ds").reset_index()
    level = raw.set_index(pd.to_datetime(raw["ds"]))[cfg.target_col].astype(float).sort_index()
    level = level.asfreq("D").ffill().dropna()
    series_id = str(raw["unique_id"].iloc[0]) if "unique_id" in raw else Path(cfg.data_path).stem.split("_")[0]

    df = pd.DataFrame({"unique_id": series_id, "ds": level.index.as_unit("ns"), "level": level.to_numpy()})
    n = len(df)
    train_end, val_end = int(n * cfg.train_ratio), int(n * (cfg.train_ratio + cfg.val_ratio))

    doy = df["ds"].dt.dayofyear
    df["clim"] = _compute_climatology(df, train_end, cfg.clim_window_years)

    anomaly = df["level"] - df["clim"]
    scale = float(anomaly.iloc[:train_end].std())
    phi = float(anomaly.iloc[:train_end].autocorr(1))
    df["y"] = anomaly / scale
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    weather_means, weather_stds = {}, {}
    if cfg.use_weather:
        w = _load_weather(cfg, pd.DatetimeIndex(df["ds"]))
        train_w = w.iloc[:train_end]
        for col in WEATHER_NUM:
            m = float(train_w[col].mean())
            s = float(train_w[col].std())
            if s == 0.0 or np.isnan(s):
                s = 1.0
            weather_means[col] = m
            weather_stds[col] = s
            df[col] = ((w[col] - m) / s).to_numpy()
        for flag in WEATHER_FLAGS:
            df[flag] = w[flag].to_numpy()

    if cfg.use_temp_forecast and cfg.temp_model_path is not None:
        raw_w = _load_weather(cfg, pd.DatetimeIndex(df["ds"])) if not cfg.use_weather else w
        df[TEMP_FCST_COL] = _build_temp_forecast_col(df, raw_w, cfg, train_end)

    if cfg.use_level_derivs:
        for lag, col in ((1, "level_diff_1d"), (3, "level_diff_3d"), (7, "level_diff_7d")):
            diff = df["level"].diff(lag).fillna(0.0)
            s = float(diff.iloc[:train_end].std())
            df[col] = diff / (s if s > 0.0 else 1.0)

    if cfg.use_ae and cfg.ae_score_path is not None:
        df[AE_COL] = _load_ae_causal_score(cfg, pd.DatetimeIndex(df["ds"]), train_end, val_end)

    meta = DatasetMetadata(
        series_id=series_id,
        scale=scale,
        phi=phi,
        level_mean=float(df["level"].iloc[:train_end].mean()),
        weather_means=weather_means,
        weather_stds=weather_stds,
    )
    logger.info(
        "%d days: train=%d val=%d test=%d | anomaly std=%.1f cm, lag-1 ACF=%.3f | "
        "clim_win=%s | weather=%s | derivs=%s | ae=%s | temp_fcst=%s",
        n, train_end, val_end - train_end, n - val_end, scale, phi,
        cfg.clim_window_years, cfg.use_weather, cfg.use_level_derivs,
        (cfg.use_ae and cfg.ae_score_path is not None),
        (cfg.use_temp_forecast and cfg.temp_model_path is not None),
    )
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy(), meta


# ----------------------------------------------------------------------------
# Chronos-3
# ----------------------------------------------------------------------------
def _cutoff_positions(full_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config) -> list[int]:
    n_windows = (len(test_df) - cfg.horizon) // cfg.step_size + 1
    last = len(full_df) - cfg.horizon
    return [last - i * cfg.step_size for i in reversed(range(n_windows))]


def run_chronos(train_df, val_df, test_df, cfg: Config, meta: DatasetMetadata) -> pd.DataFrame:
    """Zero-shot forecasts of the level in cm. Each window only ever sees its own past."""
    t0 = time.perf_counter()
    pipeline = Chronos3Pipeline.from_pretrained(
        cfg.chronos_id,
        device_map=cfg.device if _use_cuda(cfg) else "cpu",
        dtype=torch.bfloat16 if _use_cuda(cfg) else torch.float32,
        token=token,
    )
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    ctx_cols = ["ds", "level"]
    if cfg.use_weather and cfg.use_weather_in_chronos:
        ctx_cols.extend(WEATHER_COLS)
    if cfg.use_ae and cfg.use_ae_in_chronos and AE_COL in full_df.columns:
        ctx_cols.append(AE_COL)

    contexts, cutoffs = [], {}
    for i, pos in enumerate(_cutoff_positions(full_df, test_df, cfg)):
        ctx = full_df.iloc[:pos][ctx_cols].copy()
        ctx["unique_id"] = f"w{i:04d}"
        contexts.append(ctx)
        cutoffs[f"w{i:04d}"] = ctx["ds"].iloc[-1]

    kwargs = dict(
        prediction_length=cfg.horizon,
        quantile_levels=list(cfg.quantiles),
        id_column="unique_id",
        timestamp_column="ds",
        target="level",
        batch_size=cfg.chronos_batch_size,
        cross_learning=False,
    )
    text = None
    if cfg.nudge_note and os.getenv("AWS_ACCESS_KEY_ID"):
        from chronos.chronos3.text import BedrockTranslator

        translator = BedrockTranslator(
            cfg.bedrock_id,
            region_name=cfg.aws_region,
            context_length=getattr(pipeline, "model_context_length", 2048),
        )
        text = cfg.nudge_note
        parts = []
        for ctx in contexts:
            t = translator.translate_df(
                ctx, cfg.nudge_note, prediction_length=cfg.horizon,
                id_column="unique_id", timestamp_column="ds", target="level",
            )
            parts.append(pipeline.predict_df(ctx, text=t, **kwargs))
        pred = pd.concat(parts, ignore_index=True)
    else:
        pred = pipeline.predict_df(pd.concat(contexts, ignore_index=True), **kwargs)

        alone = pipeline.predict_df(contexts[0], **kwargs)["0.5"].to_numpy()
        batched = pred.loc[pred["unique_id"] == "w0000", "0.5"].to_numpy()
        gap = float(np.max(np.abs(alone - batched)))
        if gap > 0.05 * meta.scale:
            raise RuntimeError(f"Chronos forecast depends on the other windows in the batch (gap {gap:.1f} cm).")

    pred["cutoff"] = pred["unique_id"].map(cutoffs)
    pred["unique_id"] = meta.series_id
    pred["ds"] = pd.to_datetime(pred["ds"]).dt.as_unit("ns")
    if not (pred["ds"] > pred["cutoff"]).all():
        raise ValueError("Forecast date is not after its cutoff.")

    if text is None and cfg.nudge_amp != 0.0:
        lead = (pred["ds"] - pred["cutoff"]).dt.days.to_numpy() - 1
        nudge = cfg.nudge_amp * np.exp(-0.5 * ((lead - cfg.nudge_peak) / cfg.nudge_sigma) ** 2)
        for q in cfg.quantiles:
            pred[str(q)] += nudge
        logger.warning("Chronos forecast was nudged by up to %.0f cm: not a fair benchmark.", cfg.nudge_amp)

    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Chronos finished in %.1fs", time.perf_counter() - t0)
    return pred.sort_values("ds").reset_index(drop=True)


# ----------------------------------------------------------------------------
# NeuralForecast models
# ----------------------------------------------------------------------------
class LastValueNorm(TemporalNorm):
    """Shifts the target of each input window by its latest observed value."""

    def __init__(self):
        super().__init__(scaler_type="identity", dim=1)

    def transform(self, x, mask):
        target, observed = x[:, :, 0], mask[:, :, 0] > 0
        steps = torch.arange(x.shape[1], device=x.device).view(1, -1, *[1] * (target.ndim - 2))
        last = (observed * steps).argmax(dim=1, keepdim=True)
        shift = torch.zeros_like(x[:, :1])
        shift[:, :, 0] = target.gather(1, last)
        self.x_shift, self.x_scale = shift, torch.ones_like(shift)
        return x - shift

    def inverse_transform(self, z, x_shift=None, x_scale=None):
        x_shift = self.x_shift if x_shift is None else x_shift
        x_scale = self.x_scale if x_scale is None else x_scale
        return z * x_scale + x_shift


def _add_damped_persistence(model, phi: float) -> None:
    """Makes the model output a correction on top of damped persistence of the anomaly."""
    decay = phi ** torch.arange(1, model.h + 1, dtype=torch.float32)
    own_offset = 1.0 if isinstance(model, (NBEATS, NHITS)) else 0.0

    def hook(module, args, output):
        last = args[0]["insample_y"][:, -1]
        factor = decay.to(output.device, output.dtype) - own_offset
        return output + (last * factor).reshape(output.shape)

    model.register_forward_hook(hook)


def _build_model(name: str, cfg: Config, meta: DatasetMetadata, mode: str):
    kwargs = dict(
        h=cfg.horizon,
        input_size=cfg.input_size,
        max_steps=cfg.max_steps,
        val_check_steps=cfg.val_check_steps,
        early_stop_patience_steps=cfg.early_stop_patience_steps,
        learning_rate=cfg.learning_rate,
        num_lr_decays=3,
        batch_size=cfg.batch_size,
        windows_batch_size=cfg.windows_batch_size,
        scaler_type="identity",
        loss=HuberLoss(),
        accelerator="gpu" if _use_cuda(cfg) else "cpu",
        devices=1,
        precision=cfg.precision,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        logger=False,
    )
    if name in FUTR_MODELS:
        kwargs["futr_exog_list"] = _futr_cols(cfg)
    hist_cols = _hist_cols(cfg)
    if hist_cols and name in HIST_MODELS:
        kwargs["hist_exog_list"] = hist_cols
    if name == "PatchTST":
        kwargs["revin"] = False
    model = MODELS[name](**kwargs)
    if mode == "change":
        model.scaler = LastValueNorm()
    elif mode == "damped":
        _add_damped_persistence(model, meta.phi)
    elif mode != "normal":
        raise ValueError(f"Unknown target_mode: {mode}")
    return model


def run_neuralforecast(train_df, val_df, test_df, cfg: Config, meta: DatasetMetadata):
    t0 = time.perf_counter()
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    n_windows = len(_cutoff_positions(full_df, test_df, cfg))
    clim = full_df.set_index("ds")["clim"]
    change_y = (full_df["level"] - meta.level_mean) / meta.scale
    torch.set_float32_matmul_precision("high")

    hist_cols = _hist_cols(cfg)
    merged = None
    for name in cfg.nf_models:
        mode = _mode_for_model(name, cfg)
        model_df = full_df.assign(y=change_y) if mode == "change" else full_df
        nf = NeuralForecast(models=[_build_model(name, cfg, meta, mode)], freq="D")
        cols = ["unique_id", "ds", "y"]
        if name in FUTR_MODELS:
            cols.extend(_futr_cols(cfg))
        if hist_cols and name in HIST_MODELS:
            cols.extend(hist_cols)
        cv = nf.cross_validation(
            df=model_df[cols],
            n_windows=n_windows,
            step_size=cfg.step_size,
            val_size=len(val_df),
            refit=False,
        ).reset_index()
        cv["ds"] = pd.to_datetime(cv["ds"]).dt.as_unit("ns")
        cv["cutoff"] = pd.to_datetime(cv["cutoff"]).dt.as_unit("ns")
        offset = meta.level_mean if mode == "change" else cv["ds"].map(clim)
        cv[name] = cv[name] * meta.scale + offset
        part = cv[["unique_id", "ds", "cutoff", name]]
        merged = part if merged is None else merged.merge(part, on=["unique_id", "ds", "cutoff"], validate="1:1")
        logger.info("Finished %s (mode=%s)", name, mode)
        del nf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("NeuralForecast finished in %.1fs", time.perf_counter() - t0)
    return merged.sort_values("ds").reset_index(drop=True), list(cfg.nf_models)


# ----------------------------------------------------------------------------
# Ensemble and evaluation
# ----------------------------------------------------------------------------
def collect_predictions(full_df, pred_c3, pred_nf, nf_model_names, cfg: Config, meta: DatasetMetadata) -> pd.DataFrame:
    lookup = full_df.set_index("ds")
    out = pred_nf.set_index("ds")[["cutoff", *nf_model_names]].copy()
    c3 = pred_c3.set_index("ds")
    if not c3.index.equals(out.index) or not (c3["cutoff"] == out["cutoff"]).all():
        raise ValueError("Chronos and NeuralForecast windows do not line up.")

    out[cfg.chronos_id] = c3["0.5"]
    out["y_true"] = lookup.loc[out.index, "level"]
    out["naive"] = out["cutoff"].map(lookup["level"])
    out["climatology"] = lookup.loc[out.index, "clim"]
    lead = (out.index.to_series() - out["cutoff"]).dt.days
    anomaly_at_cutoff = out["cutoff"].map(lookup["level"] - lookup["clim"])
    out["damped_persistence"] = out["climatology"] + anomaly_at_cutoff * meta.phi ** lead

    # Optional strictly causal AE-gated nudge (direction = past 3-day level trend at cutoff)
    if cfg.ae_nudge_alpha != 0.0 and AE_COL in lookup.columns:
        level_trend_3d = lookup["level"].diff(3).fillna(0.0)
        score_at_cutoff = out["cutoff"].map(lookup[AE_COL])
        trend_at_cutoff = out["cutoff"].map(level_trend_3d)
        is_anom = (score_at_cutoff > cfg.ae_nudge_threshold).astype(float)
        decay = np.exp(-lead / cfg.ae_nudge_tau)
        nudge = is_anom * cfg.ae_nudge_alpha * trend_at_cutoff * decay
        for m in [cfg.chronos_id, *nf_model_names]:
            out[m] = out[m] + nudge

    # Weighted ensemble across available configured models (zero extra training cost)
    active_weights: dict[str, float] = {}
    for key, w in cfg.ensemble_weights.items():
        col = cfg.chronos_id if key == "chronos" else key
        if w > 0 and col in out.columns:
            active_weights[col] = w
    if len(active_weights) >= 2:
        total_w = sum(active_weights.values())
        out["ensemble"] = sum((w / total_w) * out[col] for col, w in active_weights.items())

    return out


def evaluate_by_horizon(preds: pd.DataFrame, names: list[str], horizons) -> pd.DataFrame:
    lead = (preds.index.to_series() - preds["cutoff"]).dt.days
    rows = []
    for h in horizons:
        part = preds[lead == h]
        if part.empty:
            continue
        naive_rmse = np.sqrt(((part["naive"] - part["y_true"]) ** 2).mean())
        for name in names:
            err = part[name] - part["y_true"]
            rmse = np.sqrt((err ** 2).mean())
            rows.append({
                "model": name,
                "horizon_days": h,
                "n": len(part),
                "mae": err.abs().mean(),
                "rmse": rmse,
                "skill_vs_naive": 1 - rmse / naive_rmse,
            })
    return pd.DataFrame(rows)


def evaluate_all_models(preds: pd.DataFrame, names: list[str], cfg: Config, anomaly_dates):
    summary = evaluate_with_and_without_anomalies(
        preds["y_true"],
        {n: preds[n] for n in names},
        anomaly_dates,
        y_clim=preds["climatology"],
        y_pers=preds["naive"],
    )
    return summary, evaluate_by_horizon(preds, names, cfg.eval_horizons)


def compare_target_modes(train_df, val_df, cfg: Config, meta: DatasetMetadata, models=None) -> pd.DataFrame:
    fit_df, stop_df = train_df.iloc[: -len(val_df)], train_df.iloc[-len(val_df):]
    level = pd.concat([train_df, val_df]).set_index("ds")["level"]
    tables = []
    for mode in ("normal", "change", "damped"):
        trial = replace(cfg, target_mode=mode, model_modes={}, nf_models=tuple(models or cfg.nf_models))
        preds, names = run_neuralforecast(fit_df, stop_df, val_df, trial, meta)
        preds = preds.set_index("ds")
        preds["y_true"] = level.loc[preds.index]
        preds["naive"] = preds["cutoff"].map(level)
        tables.append(evaluate_by_horizon(preds, names, cfg.eval_horizons).assign(target_mode=mode))
    result = pd.concat(tables)
    return result.pivot(index=["model", "target_mode"], columns="horizon_days", values="skill_vs_naive")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(cfg: Config = Config()):
    train_df, val_df, test_df, meta = load_and_split_data(cfg)
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    pred_c3 = run_chronos(train_df, val_df, test_df, cfg, meta)
    pred_nf, nf_names = run_neuralforecast(train_df, val_df, test_df, cfg, meta)

    preds = collect_predictions(full_df, pred_c3, pred_nf, nf_names, cfg, meta)
    names = [cfg.chronos_id, *nf_names]
    if "ensemble" in preds.columns:
        names.append("ensemble")
    names.extend(["naive", "climatology", "damped_persistence"])

    summary, horizons = evaluate_all_models(preds, names, cfg, load_anomaly_dates(cfg.anomaly_path))

    Path(cfg.out_path).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg.out_path)
    horizons.to_csv(cfg.horizon_out_path, index=False)
    print(summary.to_string())
    print(horizons.to_string(index=False))
    return summary, horizons


if __name__ == "__main__":
    main()
