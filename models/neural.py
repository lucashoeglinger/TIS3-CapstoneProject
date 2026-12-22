from collections.abc import Iterator
from dataclasses import dataclass
import gc
import logging
import os
from pathlib import Path
import time

import torch
from chronos import Chronos3Pipeline
from neuralforecast import NeuralForecast
from neuralforecast.losses.pytorch import MSE
from neuralforecast.models import NHITS, PatchTST, TFT
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from utils.scoring import evaluate_with_and_without_anomalies, load_anomaly_dates

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Config:
    data_path: Path = Path("../data/clean/kienstock_climatology.parquet")
    out_path: Path = Path("../data/clean/kienstock_eval_summary.csv")
    anomaly_path: Path = Path("../data/processed/kienstock_anomalies.parquet")
    target_col: str = "level_cm"
    clim_col: str | None = "clim_mean"  # Used for baseline comparison if present
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    horizon: int = 30
    step_size: int = 30
    input_size: int = 180
    max_steps: int = 1500
    windows_batch_size: int = 128
    precision: str = "bf16-mixed"
    chronos_id: str = "amazon/chronos-3-large"
    chronos_batch_size: int = 32  # Lower to 8 or 16 if GPU OOMs
    device: str = "cuda"
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    nudge_note: str = ""
    nudge_amp: float = 0.0
    nudge_peak: int = 15
    nudge_sigma: float = 5.0
    bedrock_id: str = "us.anthropic.claude-opus-5-5"
    aws_region: str = "eu-central-1"


@dataclass(frozen=True)
class DatasetMetadata:
    series_id: str
    exog_cols: tuple[str, ...]
    freq: int | str
    has_climatology: bool


def load_and_split_data(
    cfg: Config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DatasetMetadata]:
    """Loads the parquet file, reindexes to a continuous grid, and splits into train/val/test."""
    logger.info("Loading dataset from %s", cfg.data_path)
    raw_df = pd.read_parquet(cfg.data_path)

    # 1. Infer series_id from filename prefix or existing column
    if "unique_id" in raw_df.columns:
        series_id = str(raw_df["unique_id"].iloc[0])
    else:
        series_id = cfg.data_path.stem.split("_")[0]

    # 2. Extract timestamp column from index or existing columns
    if isinstance(raw_df.index, pd.DatetimeIndex):
        ds_series = raw_df.index.to_series().reset_index(drop=True)
        freq: int | str = pd.infer_freq(raw_df.index) or "D"
        df = raw_df.reset_index(drop=True)
    elif "ds" in raw_df.columns:
        df = raw_df.reset_index(drop=True)
        ds_series = pd.to_datetime(df["ds"])
        freq = (
            pd.infer_freq(pd.DatetimeIndex(ds_series)) or "D"
            if pd.api.types.is_datetime64_any_dtype(ds_series)
            else 1
        )
    else:
        df = raw_df.reset_index(drop=True)
        ds_series = pd.Series(np.arange(len(df)))
        freq = 1

    if cfg.target_col not in df.columns:
        raise ValueError(
            f"Target column '{cfg.target_col}' not found in {list(df.columns)}"
        )

    # 3. Keep benchmark strictly univariate to prevent future covariate leakage
    exog_cols: tuple[str, ...] = ()
    has_clim = bool(cfg.clim_col and cfg.clim_col in df.columns)

    df = df.assign(
        unique_id=series_id,
        ds=ds_series,
        y=df[cfg.target_col],
    )

    # 4. Reindex ONCE onto a continuous grid so Chronos and NeuralForecast share identical dates
    if isinstance(freq, str):
        df = (
            df.set_index("ds")
            .reindex(pd.date_range(df["ds"].min(), df["ds"].max(), freq=freq))
            .ffill()
            .reset_index()
            .rename(columns={"index": "ds"})
        )
        df["ds"] = pd.to_datetime(df["ds"]).dt.as_unit("ns")
        df["unique_id"] = series_id

    meta = DatasetMetadata(
        series_id=series_id,
        exog_cols=exog_cols,
        freq=freq,
        has_climatology=has_clim,
    )

    n = len(df)
    train_end = int(n * cfg.train_ratio)
    val_end = int(n * (cfg.train_ratio + cfg.val_ratio))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    logger.info(
        "Split %d rows -> train=%d, val=%d, test=%d | target='%s', freq=%s, exog=%s",
        n,
        len(train_df),
        len(val_df),
        len(test_df),
        cfg.target_col,
        meta.freq,
        meta.exog_cols,
    )

    return train_df, val_df, test_df, meta


def iter_rolling_windows(
    history_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yields rolling windows anchored backward from the end to match NeuralForecast CV."""
    full_df = pd.concat([history_df, test_df], ignore_index=True)
    n_windows = (len(test_df) - cfg.horizon) // cfg.step_size + 1

    last_cutoff = len(full_df) - cfg.horizon
    cutoffs = [last_cutoff - i * cfg.step_size for i in reversed(range(n_windows))]

    for cutoff in cutoffs:
        context = full_df.iloc[:cutoff].copy()
        target = full_df.iloc[cutoff : cutoff + cfg.horizon].copy()
        yield context, target


def _apply_gaussian_nudge(pred_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Applies a Gaussian perturbation to quantile predictions if configured."""
    if cfg.nudge_amp == 0.0:
        return pred_df

    steps = np.arange(cfg.horizon)
    nudge = cfg.nudge_amp * np.exp(
        -0.5 * ((steps - cfg.nudge_peak) / cfg.nudge_sigma) ** 2
    )

    for q in cfg.quantiles:
        col = str(q)
        if col in pred_df.columns:
            pred_df[col] += nudge
    return pred_df


def run_chronos(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Config,
    meta: DatasetMetadata,
) -> pd.DataFrame:
    """Runs batched rolling-window inference using Chronos-3 with a live progress bar."""
    t0 = time.perf_counter()
    use_cuda = cfg.device.startswith("cuda") and torch.cuda.is_available()
    device = cfg.device if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32

    logger.info(
        "Loading Chronos model '%s' on %s (%s)...",
        cfg.chronos_id,
        device,
        dtype,
    )
    pipeline = Chronos3Pipeline.from_pretrained(
        cfg.chronos_id, device_map=device, torch_dtype=dtype
    )

    translator = None
    if os.getenv("AWS_ACCESS_KEY_ID") and cfg.nudge_note:
        from chronos.chronos3.text import BedrockTranslator

        logger.info("Initializing BedrockTranslator (%s)...", cfg.bedrock_id)
        translator = BedrockTranslator(
            cfg.bedrock_id,
            region_name=cfg.aws_region,
            context_length=getattr(pipeline, "model_context_length", 2048),
        )
    elif cfg.nudge_amp != 0.0:
        logger.info(
            "Applying Gaussian nudge (amp=%.2f, peak=%d)",
            cfg.nudge_amp,
            cfg.nudge_peak,
        )

    max_ctx = getattr(pipeline, "model_context_length", 2048)
    history_df = pd.concat([train_df, val_df], ignore_index=True)

    # Prepare synthetic series IDs for each window so Chronos batches them on GPU
    ctx_list, futr_list = [], []
    for i, (ctx, tgt) in enumerate(iter_rolling_windows(history_df, test_df, cfg)):
        win_id = f"{meta.series_id}__w{i:04d}"

        ctx_slice = ctx.tail(max_ctx).copy()
        ctx_slice["unique_id"] = win_id
        ctx_list.append(ctx_slice)

        if meta.exog_cols:
            futr_slice = tgt[["ds", *meta.exog_cols]].copy()
            futr_slice["unique_id"] = win_id
            futr_list.append(futr_slice)

    n_windows = len(ctx_list)
    n_batches = (n_windows + cfg.chronos_batch_size - 1) // cfg.chronos_batch_size
    logger.info(
        "Running batched Chronos inference across %d windows in %d batches (batch_size=%d, ctx_len=%d)...",
        n_windows,
        n_batches,
        cfg.chronos_batch_size,
        max_ctx,
    )

    predictions = []
    batch_indices = range(0, n_windows, cfg.chronos_batch_size)

    for start in tqdm(
        batch_indices, total=n_batches, desc="Chronos batches", unit="batch"
    ):
        end = start + cfg.chronos_batch_size
        batch_slices = ctx_list[start:end]

        batch_ctx = pd.concat(batch_slices, ignore_index=True)
        batch_futr = (
            pd.concat(futr_list[start:end], ignore_index=True)
            if futr_list
            else None
        )

        predict_kwargs = {
            "future_df": batch_futr,
            "prediction_length": cfg.horizon,
            "quantile_levels": list(cfg.quantiles),
            "id_column": "unique_id",
            "timestamp_column": "ds",
            "target": "y",
            "batch_size": cfg.chronos_batch_size,
        }

        if translator is not None:
            text_ctx = [
                translator.translate_df(
                    c, cfg.nudge_note, prediction_length=cfg.horizon
                )
                for c in batch_slices
            ]
            batch_pred = pipeline.predict_df(
                batch_ctx, text=text_ctx, **predict_kwargs
            )
        else:
            batch_pred = pipeline.predict_df(batch_ctx, **predict_kwargs)

        expected_rows = len(batch_slices) * cfg.horizon
        if len(batch_pred) != expected_rows:
            raise ValueError(
                f"Unexpected row count: got {len(batch_pred)}, "
                f"expected {expected_rows} ({len(batch_slices)} windows × {cfg.horizon} horizon)."
            )

        batch_cutoffs = [c["ds"].iloc[-1] for c in batch_slices]
        batch_pred = batch_pred.reset_index(drop=True).copy()
        batch_pred["unique_id"] = meta.series_id
        batch_pred["cutoff"] = np.repeat(batch_cutoffs, cfg.horizon)

        if translator is None and cfg.nudge_amp != 0.0:
            batch_pred = batch_pred.groupby(
                "cutoff", group_keys=False
            ).apply(lambda g: _apply_gaussian_nudge(g.copy(), cfg))

        predictions.append(batch_pred)

    pred_df = pd.concat(predictions, ignore_index=True)

    elapsed = time.perf_counter() - t0
    logger.info("Chronos batched inference completed in %.1fs", elapsed)

    del pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return pred_df


def _build_model(name: str, cfg: Config, exog: list[str]):
    """Constructs a single NeuralForecast model with memory-friendly settings."""
    common = {
        "input_size": cfg.input_size,
        "h": cfg.horizon,
        "max_steps": cfg.max_steps,
        "val_check_steps": 50,
        "early_stop_patience_steps": 5,
        "scaler_type": "robust",
        "loss": MSE(),
        "windows_batch_size": cfg.windows_batch_size,
        "accelerator": "gpu" if (cfg.device.startswith("cuda") and torch.cuda.is_available()) else "cpu",
        "devices": 1,
        "precision": cfg.precision,
        "enable_progress_bar": False,
        "enable_checkpointing": False,
        "logger": False,
    }
    if name == "NHITS":
        return NHITS(futr_exog_list=exog or None, **common)
    if name == "PatchTST":
        return PatchTST(**common)
    if name == "TFT":
        return TFT(futr_exog_list=exog or None, **common)
    raise ValueError(f"Unknown model: {name}")


def run_neuralforecast(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: Config,
    meta: DatasetMetadata,
) -> tuple[pd.DataFrame, list[str]]:
    """Trains and cross-validates NeuralForecast baseline models sequentially."""
    t0 = time.perf_counter()
    exog = list(meta.exog_cols)
    req_cols = ["unique_id", "ds", "y", *exog]
    full_df = pd.concat(
        [train_df[req_cols], val_df[req_cols], test_df[req_cols]],
        ignore_index=True,
    )
    n_windows = (len(test_df) - cfg.horizon) // cfg.step_size + 1
    model_keys = ["NHITS", "PatchTST", "TFT"]

    logger.info(
        "Training & cross-validating %s sequentially (%d windows, input_size=%d, max_steps=%d)...",
        model_keys,
        n_windows,
        cfg.input_size,
        cfg.max_steps,
    )

    torch.set_float32_matmul_precision("high")
    results: dict[str, pd.DataFrame] = {}

    for key in model_keys:
        model = _build_model(key, cfg, exog)
        model_name = str(model)
        nf = NeuralForecast(models=[model], freq=meta.freq)
        cv_df = nf.cross_validation(
            df=full_df,
            n_windows=n_windows,
            step_size=cfg.step_size,
            val_size=len(val_df),
            refit=False,
        )
        results[model_name] = cv_df.reset_index()
        logger.info("Finished %s", model_name)

        del model, nf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model_names = [m for m in model_keys if m in results]
    merged = results[model_names[0]]
    for name in model_names[1:]:
        merged = merged.merge(
            results[name][["unique_id", "ds", "cutoff", name]],
            on=["unique_id", "ds", "cutoff"],
            how="inner",
        )

    elapsed = time.perf_counter() - t0
    logger.info("NeuralForecast sequential run completed in %.1fs", elapsed)
    return merged, model_names


def evaluate_all_models(
    full_df: pd.DataFrame,
    pred_c3: pd.DataFrame,
    pred_nf: pd.DataFrame,
    nf_model_names: list[str],
    cfg: Config,
    meta: DatasetMetadata,
    anomaly_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Aligns predictions against ground truth, persistence, and optional climatology."""
    use_clim = bool(meta.has_climatology and cfg.clim_col)
    logger.info(
        "Evaluating forecasts against persistence%s...",
        " and climatology" if use_clim else "",
    )
    ds_lookup = full_df.set_index("ds")

    pred_nf = pred_nf.copy()
    pred_c3 = pred_c3.copy()
    for df in (pred_nf, pred_c3):
        for col in ("cutoff", "ds"):
            df[col] = pd.to_datetime(df[col]).dt.as_unit("ns")

    pred_nf["y_pers"] = pred_nf["cutoff"].map(ds_lookup["y"])
    if use_clim:
        pred_nf["y_clim"] = pred_nf["ds"].map(ds_lookup[cfg.clim_col])
        if pred_nf["y_clim"].isna().any():
            logger.warning(
                "Climatology column has NaNs; disabling climatology baseline."
            )
            use_clim = False

    nf_indexed = pred_nf.set_index(["cutoff", "ds"]).sort_index()
    c3_indexed = pred_c3.set_index(["cutoff", "ds"]).sort_index()

    if not nf_indexed.index.equals(c3_indexed.index):
        common = nf_indexed.index.intersection(c3_indexed.index)
        logger.warning(
            "Index mismatch between NeuralForecast (%d) and Chronos (%d); using %d shared rows.",
            len(nf_indexed),
            len(c3_indexed),
            len(common),
        )
        nf_indexed = nf_indexed.loc[common]
        c3_indexed = c3_indexed.loc[common]

    y_true = nf_indexed["y"]
    y_pers = nf_indexed["y_pers"]
    y_clim = nf_indexed["y_clim"] if use_clim else None

    predictions = {cfg.chronos_id: c3_indexed["0.5"]}
    for name in nf_model_names:
        predictions[name] = nf_indexed[name]

    return evaluate_with_and_without_anomalies(
        y_true, predictions, anomaly_dates, y_clim=y_clim, y_pers=y_pers
    )


def main(cfg: Config = Config()) -> pd.DataFrame:
    t_start = time.perf_counter()
    logger.info("Starting evaluation pipeline for '%s'", cfg.data_path.stem)

    # Loaded before training, so a missing file fails right away.
    anomaly_dates = load_anomaly_dates(cfg.anomaly_path)

    train_df, val_df, test_df, meta = load_and_split_data(cfg)
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    pred_c3 = run_chronos(train_df, val_df, test_df, cfg, meta)
    pred_nf, nf_model_names = run_neuralforecast(
        train_df, val_df, test_df, cfg, meta
    )

    summary = evaluate_all_models(
        full_df, pred_c3, pred_nf, nf_model_names, cfg, meta, anomaly_dates
    )

    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(cfg.out_path)
    logger.info(
        "Saved evaluation summary to %s (total time: %.1fs)",
        cfg.out_path,
        time.perf_counter() - t_start,
    )

    print(summary)
    return summary


if __name__ == "__main__":
    main()