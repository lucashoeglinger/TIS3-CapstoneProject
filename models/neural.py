"""Rolling-window river level forecasting: Chronos-3 vs. NeuralForecast models.

Every prediction returned by this module is a water level in cm, indexed by forecast date.
"""
from dataclasses import dataclass, replace
import gc
import logging
import os
from pathlib import Path
import time

from chronos import Chronos3Pipeline
from neuralforecast.losses.pytorch import BasePointLoss, HuberLoss
from neuralforecast import NeuralForecast
from neuralforecast.common._scalers import TemporalNorm
from neuralforecast.models import DLinear, NBEATS, NHITS, PatchTST, TFT, TiDE, TimesNet
import numpy as np
import pandas as pd
import torch

from utils.scoring import evaluate_with_and_without_anomalies, load_anomaly_dates
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

CALENDAR = ["doy_sin", "doy_cos"]
FUTR_MODELS = {"NHITS", "TFT", "TiDE"}
MODELS = {"DLinear": DLinear, "NBEATS": NBEATS, "NHITS": NHITS, "PatchTST": PatchTST,
          "TFT": TFT, "TiDE": TiDE}


@dataclass(frozen=True)
class Config:
    data_path: Path = Path("../data/processed/kienstock_clean.parquet")
    out_path: Path = Path("../data/outputs/kienstock_eval_summary.csv")
    horizon_out_path: Path = Path("../data/outputs/kienstock_horizon_summary.csv")
    anomaly_path: Path = Path("../data/processed/kienstock_anomalies.parquet")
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
    # "damped": neural models learn a correction to damped persistence
    # "change": neural models predict the change from the latest measurement
    # "normal": neural models predict the deviation from the seasonal normal
    target_mode: str = "damped"
    # Optional scenario adjustments of the Chronos forecast. Keep them off when benchmarking.
    nudge_note: str = ""
    nudge_amp: float = 0.0  # cm, added to the level
    nudge_peak: int = 15
    nudge_sigma: float = 5.0
    bedrock_id: str = "us.anthropic.claude-opus-5-5"
    aws_region: str = "eu-central-1"


@dataclass(frozen=True)
class DatasetMetadata:
    series_id: str
    scale: float  # std of the training anomaly in cm
    phi: float    # lag-1 autocorrelation of the training anomaly
    level_mean: float  # mean training level in cm


def _use_cuda(cfg: Config) -> bool:
    return cfg.device.startswith("cuda") and torch.cuda.is_available()


def load_and_split_data(cfg: Config):
    """Daily grid, climatology from the TRAINING years only, scaled anomaly as target `y`."""
    raw = pd.read_parquet(cfg.data_path)
    if isinstance(raw.index, pd.DatetimeIndex):
        raw = raw.rename_axis("ds").reset_index()
    level = raw.set_index(pd.to_datetime(raw["ds"]))[cfg.target_col].astype(float).sort_index()
    level = level.asfreq("D").ffill().dropna()
    series_id = str(raw["unique_id"].iloc[0]) if "unique_id" in raw else Path(cfg.data_path).stem.split("_")[0]

    df = pd.DataFrame({"unique_id": series_id, "ds": level.index.as_unit("ns"), "level": level.to_numpy()})
    n = len(df)
    train_end, val_end = int(n * cfg.train_ratio), int(n * (cfg.train_ratio + cfg.val_ratio))

    # Day-of-year climatology, smoothed circularly over 31 days
    doy = df["ds"].dt.dayofyear
    by_day = df.iloc[:train_end].groupby(doy.iloc[:train_end])["level"].mean().reindex(range(1, 367)).interpolate()
    wrapped = pd.concat([by_day.iloc[-15:], by_day, by_day.iloc[:15]])
    smooth = wrapped.rolling(31, center=True, min_periods=1).mean().iloc[15:-15]
    df["clim"] = doy.map(smooth)

    anomaly = df["level"] - df["clim"]
    scale = float(anomaly.iloc[:train_end].std())
    phi = float(anomaly.iloc[:train_end].autocorr(1))
    df["y"] = anomaly / scale
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    meta = DatasetMetadata(series_id, scale, phi, float(df["level"].iloc[:train_end].mean()))
    logger.info("%d days: train=%d val=%d test=%d | anomaly std=%.1f cm, lag-1 ACF=%.3f",
                n, train_end, val_end - train_end, n - val_end, scale, phi)
    return df.iloc[:train_end].copy(), df.iloc[train_end:val_end].copy(), df.iloc[val_end:].copy(), meta


def _cutoff_positions(full_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config) -> list[int]:
    """Row index of the first forecast day of each window (same anchoring as cross_validation)."""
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
    )
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    contexts, cutoffs = [], {}
    for i, pos in enumerate(_cutoff_positions(full_df, test_df, cfg)):
        ctx = full_df.iloc[:pos][["ds", "level"]].copy()
        ctx["unique_id"] = f"w{i:04d}"
        contexts.append(ctx)
        cutoffs[f"w{i:04d}"] = ctx["ds"].iloc[-1]

    kwargs = dict(
        prediction_length=cfg.horizon, quantile_levels=list(cfg.quantiles),
        id_column="unique_id", timestamp_column="ds", target="level", batch_size=cfg.chronos_batch_size,
        # The default is True: series in a batch then share information. These windows overlap,
        # so an earlier window could read its own future from the context of a later one.
        cross_learning=False,
    )
    text = None
    if cfg.nudge_note and os.getenv("AWS_ACCESS_KEY_ID"):
        from chronos.chronos3.text import BedrockTranslator

        translator = BedrockTranslator(cfg.bedrock_id, region_name=cfg.aws_region,
                                       context_length=getattr(pipeline, "model_context_length", 2048))
        text = cfg.nudge_note
        parts = []
        for ctx in contexts:  # one series per call, so each text belongs to its own window
            t = translator.translate_df(ctx, cfg.nudge_note, prediction_length=cfg.horizon,
                                        id_column="unique_id", timestamp_column="ds", target="level")
            parts.append(pipeline.predict_df(ctx, text=t, **kwargs))
        pred = pd.concat(parts, ignore_index=True)
    else:
        pred = pipeline.predict_df(pd.concat(contexts, ignore_index=True), **kwargs)

        # Leakage guard: a window forecast alone must match the same window forecast in the batch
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


class LastValueNorm(TemporalNorm):
    """Shifts the target of each input window by its latest observed value.

    A network output of 0 then means "the level stays as it is". Calendar features are left unchanged.
    """

    def __init__(self):
        super().__init__(scaler_type="identity", dim=1)

    def transform(self, x, mask):
        # x is [windows, time, channels, series]; channel 0 is the target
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
    # NBEATS and NHITS already add the latest value to their own output
    own_offset = 1.0 if isinstance(model, (NBEATS, NHITS)) else 0.0

    def hook(module, args, output):
        last = args[0]["insample_y"][:, -1]                    # [windows, 1]
        factor = decay.to(output.device, output.dtype) - own_offset
        return output + (last * factor).reshape(output.shape)

    model.register_forward_hook(hook)


def _build_model(name: str, cfg: Config, meta: DatasetMetadata):
    kwargs = dict(
        h=cfg.horizon, input_size=cfg.input_size, max_steps=cfg.max_steps,
        val_check_steps=cfg.val_check_steps, early_stop_patience_steps=cfg.early_stop_patience_steps,
        learning_rate=cfg.learning_rate, num_lr_decays=3,
        batch_size=cfg.batch_size, windows_batch_size=cfg.windows_batch_size,
        # `y` is already scaled globally; "change" mode swaps in LastValueNorm below.
        scaler_type="identity",
        loss=HuberLoss(), accelerator="gpu" if _use_cuda(cfg) else "cpu", devices=1, precision=cfg.precision,
        enable_progress_bar=False, enable_model_summary=False, enable_checkpointing=False, logger=False,
    )
    if name in FUTR_MODELS:
        kwargs["futr_exog_list"] = CALENDAR
    if name == "PatchTST":
        kwargs["revin"] = False  # same reason as scaler_type
    model = MODELS[name](**kwargs)
    if cfg.target_mode == "change":
        model.scaler = LastValueNorm()
    elif cfg.target_mode == "damped":
        _add_damped_persistence(model, meta.phi)
    elif cfg.target_mode != "normal":
        raise ValueError(f"Unknown target_mode: {cfg.target_mode}")
    return model


def run_neuralforecast(train_df, val_df, test_df, cfg: Config, meta: DatasetMetadata):
    """Trains each model once (validation block for early stopping), then forecasts rolling windows."""
    t0 = time.perf_counter()
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    n_windows = len(_cutoff_positions(full_df, test_df, cfg))
    clim = full_df.set_index("ds")["clim"]
    if cfg.target_mode == "change":
        full_df = full_df.assign(y=(full_df["level"] - meta.level_mean) / meta.scale)
    torch.set_float32_matmul_precision("high")

    merged = None
    for name in cfg.nf_models:
        nf = NeuralForecast(models=[_build_model(name, cfg, meta)], freq="D")
        cols = ["unique_id", "ds", "y", *(CALENDAR if name in FUTR_MODELS else [])]
        cv = nf.cross_validation(df=full_df[cols], n_windows=n_windows, step_size=cfg.step_size,
                                 val_size=len(val_df), refit=False).reset_index()
        cv["ds"] = pd.to_datetime(cv["ds"]).dt.as_unit("ns")
        cv["cutoff"] = pd.to_datetime(cv["cutoff"]).dt.as_unit("ns")
        offset = meta.level_mean if cfg.target_mode == "change" else cv["ds"].map(clim)
        cv[name] = cv[name] * meta.scale + offset  # back to cm
        part = cv[["unique_id", "ds", "cutoff", name]]
        merged = part if merged is None else merged.merge(part, on=["unique_id", "ds", "cutoff"], validate="1:1")
        logger.info("Finished %s", name)
        del nf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("NeuralForecast finished in %.1fs", time.perf_counter() - t0)
    return merged.sort_values("ds").reset_index(drop=True), list(cfg.nf_models)


def collect_predictions(full_df, pred_c3, pred_nf, nf_model_names, cfg: Config, meta: DatasetMetadata) -> pd.DataFrame:
    """One table in cm, indexed by forecast date: truth, baselines and all models."""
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
            rows.append({"model": name, "horizon_days": h, "n": len(part), "mae": err.abs().mean(),
                         "rmse": rmse, "skill_vs_naive": 1 - rmse / naive_rmse})
    return pd.DataFrame(rows)


def evaluate_all_models(preds: pd.DataFrame, names: list[str], cfg: Config, anomaly_dates):
    summary = evaluate_with_and_without_anomalies(
        preds["y_true"], {n: preds[n] for n in names}, anomaly_dates,
        y_clim=preds["climatology"], y_pers=preds["naive"],
    )
    return summary, evaluate_by_horizon(preds, names, cfg.eval_horizons)


def compare_target_modes(train_df, val_df, cfg: Config, meta: DatasetMetadata, models=None) -> pd.DataFrame:
    """Skill against persistence of the three neural setups, measured on the VALIDATION years.

    The end of the training data is used for early stopping, so the test years stay out of the choice.
    """
    fit_df, stop_df = train_df.iloc[: -len(val_df)], train_df.iloc[-len(val_df):]
    level = pd.concat([train_df, val_df]).set_index("ds")["level"]
    tables = []
    for mode in ("normal", "change", "damped"):
        trial = replace(cfg, target_mode=mode, nf_models=tuple(models or cfg.nf_models))
        preds, names = run_neuralforecast(fit_df, stop_df, val_df, trial, meta)
        preds = preds.set_index("ds")
        preds["y_true"] = level.loc[preds.index]
        preds["naive"] = preds["cutoff"].map(level)
        tables.append(evaluate_by_horizon(preds, names, cfg.eval_horizons).assign(target_mode=mode))
    result = pd.concat(tables)
    return result.pivot(index=["model", "target_mode"], columns="horizon_days", values="skill_vs_naive")


def main(cfg: Config = Config()):
    train_df, val_df, test_df, meta = load_and_split_data(cfg)
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    pred_c3 = run_chronos(train_df, val_df, test_df, cfg, meta)
    pred_nf, nf_names = run_neuralforecast(train_df, val_df, test_df, cfg, meta)

    preds = collect_predictions(full_df, pred_c3, pred_nf, nf_names, cfg, meta)
    names = [cfg.chronos_id, *nf_names, "naive", "climatology", "damped_persistence"]
    summary, horizons = evaluate_all_models(preds, names, cfg, load_anomaly_dates(cfg.anomaly_path))

    Path(cfg.out_path).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg.out_path)
    horizons.to_csv(cfg.horizon_out_path, index=False)
    print(summary.to_string())
    print(horizons.to_string(index=False))
    return summary, horizons


if __name__ == "__main__":
    main()
