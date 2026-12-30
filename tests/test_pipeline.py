"""Tests for src/pipeline.py and the building blocks of models/neural.py.

Usage
-----
From the repository root::

    uv run --locked pytest tests/test_pipeline.py -v
"""
# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from src.pipeline import build_neural_config, load_config
from models.neural import (
    Config,
    DatasetMetadata,
    LastValueNorm,
    _add_damped_persistence,
    _cutoff_positions,
    collect_predictions,
    evaluate_by_horizon,
    load_and_split_data,
)


# ----------------------------------------------------------------------------
# Config parsing and env-var expansion
# ----------------------------------------------------------------------------
def test_load_config_expands_env_vars_and_defaults(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
project:
  data_dir: ${DATA_DIR:./data}
  output_dir: ${OUTPUT_DIR:./outputs}
models:
  neural:
    max_steps: ${MAX_STEPS:5000}
    optional: ${UNSET_NO_DEFAULT}
""",
        encoding="utf-8",
    )

    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    monkeypatch.delenv("UNSET_NO_DEFAULT", raising=False)
    monkeypatch.setenv("MAX_STEPS", "120")

    cfg = load_config(cfg_file)
    assert cfg["project"]["data_dir"] == "./data"
    assert cfg["project"]["output_dir"] == "./outputs"
    assert cfg["models"]["neural"]["max_steps"] == "120"
    assert cfg["models"]["neural"]["optional"] == ""


# ----------------------------------------------------------------------------
# Frozen Config mapping
# ----------------------------------------------------------------------------
def test_build_neural_config_coerces_types_and_paths(tmp_path: Path):
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    raw_cfg = {
        "project": {"target_column": "level_cm"},
        "paths": {
            "clean_parquet": "processed/kienstock_clean.parquet",
            "anomaly_parquet": "processed/kienstock_anomalies.parquet",
            "summary_csv": "summary.csv",
            "horizons_csv": "horizons.csv",
        },
        "models": {
            "neural": {
                "eval_horizons": ["1", "7", "30"],
                "max_steps": "250",
                "batch_size": "16",
                "learning_rate": "0.0005",
                "quantiles": ["0.1", "0.5", "0.9"],
                "nf_models": ["DLinear", "NHITS"],
                "target_mode": "damped",
            }
        },
    }

    c = build_neural_config(raw_cfg, data_dir, out_dir)
    assert isinstance(c, Config)
    assert c.data_path == data_dir / "processed/kienstock_clean.parquet"
    assert c.anomaly_path == data_dir / "processed/kienstock_anomalies.parquet"
    assert c.out_path == out_dir / "summary.csv"
    assert c.horizon_out_path == out_dir / "horizons.csv"
    assert c.eval_horizons == (1, 7, 30)
    assert c.quantiles == (0.1, 0.5, 0.9)
    assert c.nf_models == ("DLinear", "NHITS")
    assert c.max_steps == 250
    assert c.batch_size == 16
    assert c.learning_rate == pytest.approx(5e-4)


# ----------------------------------------------------------------------------
# Data splitting and leakage-free climatology
# ----------------------------------------------------------------------------
def _make_daily_parquet(
    path: Path,
    weather_path: Path,
    n_days: int = 800,
    spike_last_day: float = 0.0,
) -> None:
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)
    level = 200.0 + 40.0 * np.sin(2 * np.pi * t / 365.25) + 5.0 * np.sin(t / 7.0)
    level[-1] += spike_last_day
    df = pd.DataFrame({"unique_id": "kienstock", "ds": dates, "level_cm": level})
    df.to_parquet(path, index=False)

    weather_cols = [
        "tavg",
        "tmin",
        "tmax",
        "prcp",
        "snow",
        "wspd",
        "tavg_was_missing",
        "tmin_was_missing",
        "tmax_was_missing",
        "prcp_was_missing",
        "snow_was_missing",
        "wspd_was_missing",
    ]
    weather_df = pd.DataFrame(
        {"ds": dates, **{col: np.zeros(n_days) for col in weather_cols}}
    )
    weather_df.to_parquet(weather_path, index=False)

def test_load_and_split_data_no_overlap_and_no_future_leakage(tmp_path: Path):
    p_clean = tmp_path / "clean.parquet"
    p_spike = tmp_path / "spike.parquet"
    p_weather = tmp_path / "weather.parquet"
    _make_daily_parquet(p_clean, p_weather, n_days=800, spike_last_day=0.0)
    _make_daily_parquet(p_spike, p_weather, n_days=800, spike_last_day=10_000.0)

    train1, val1, test1, meta1 = load_and_split_data(
        Config(data_path=p_clean, weather_path=p_weather)
    )
    train2, val2, test2, meta2 = load_and_split_data(
        Config(data_path=p_spike, weather_path=p_weather)
    )

    # Strict chronological split
    assert train1["ds"].max() < val1["ds"].min()
    assert val1["ds"].max() < test1["ds"].min()

    # Future spike must not affect training stats or climatology
    assert meta1.scale == pytest.approx(meta2.scale)
    assert meta1.phi == pytest.approx(meta2.phi)
    assert meta1.level_mean == pytest.approx(meta2.level_mean)
    pd.testing.assert_series_equal(train1["clim"], train2["clim"])


# ----------------------------------------------------------------------------
# Window anchoring
# ----------------------------------------------------------------------------
def test_cutoff_positions_expected_count_and_bounds():
    full_df = pd.DataFrame({"ds": pd.date_range("2020-01-01", periods=200, freq="D")})
    test_df = full_df.iloc[110:].copy()  # 90 days
    cfg = Config(horizon=30, step_size=30)

    positions = _cutoff_positions(full_df, test_df, cfg)
    # (90 - 30) // 30 + 1 = 3 windows
    assert len(positions) == 3
    assert positions == sorted(positions)
    assert all(p + cfg.horizon <= len(full_df) for p in positions)


# ----------------------------------------------------------------------------
# Custom PyTorch logic
# ----------------------------------------------------------------------------
def test_last_value_norm_shifts_target_only_and_inverts():
    norm = LastValueNorm()
    # [windows=1, time=4, channels=2, series=1]
    x = torch.tensor(
        [
            [
                [[10.0], [0.5]],
                [[12.0], [0.6]],
                [[15.0], [0.7]],  # last observed
                [[99.0], [0.8]],  # masked out
            ]
        ]
    )
    mask = torch.tensor(
        [
            [
                [[1.0], [1.0]],
                [[1.0], [1.0]],
                [[1.0], [1.0]],
                [[0.0], [1.0]],
            ]
        ]
    )

    z = norm.transform(x, mask)
    # Target channel shifted by 15.0 (last observed)
    assert torch.allclose(z[:, :, 0, :], x[:, :, 0, :] - 15.0)
    # Calendar channel unchanged
    assert torch.allclose(z[:, :, 1, :], x[:, :, 1, :])
    # Round-trip recovery
    assert torch.allclose(norm.inverse_transform(z), x)


def test_damped_persistence_hook_adds_phi_decay():
    class DummyModel(torch.nn.Module):
        def __init__(self, h: int):
            super().__init__()
            self.h = h

        def forward(self, windows_batch):
            batch_size = windows_batch["insample_y"].shape[0]
            return torch.zeros((batch_size, self.h, 1))

    phi = 0.8
    model = DummyModel(h=3)
    _add_damped_persistence(model, phi=phi)

    last_val = 10.0
    out = model({"insample_y": torch.tensor([[1.0, 2.0, last_val]])})
    expected = torch.tensor([[[last_val * phi], [last_val * phi**2], [last_val * phi**3]]])
    assert torch.allclose(out, expected)


# ----------------------------------------------------------------------------
# Prediction collection and evaluation metrics
# ----------------------------------------------------------------------------
def test_collect_predictions_raises_on_misaligned_cutoffs():
    dates = pd.date_range("2022-01-01", periods=10, freq="D")
    full_df = pd.DataFrame(
        {
            "ds": dates,
            "level": np.linspace(100, 109, 10),
            "clim": np.full(10, 100.0),
        }
    )
    meta = DatasetMetadata(
        series_id="kienstock",
        scale=10.0,
        phi=0.8,
        level_mean=100.0,
        weather_means={},
        weather_stds={},
    )
    cfg = Config()

    pred_nf = pd.DataFrame(
        {
            "ds": dates[5:8],
            "cutoff": [dates[4]] * 3,
            "DLinear": [105.0, 106.0, 107.0],
        }
    )
    pred_c3_bad = pd.DataFrame(
        {
            "ds": dates[5:8],
            "cutoff": [dates[3]] * 3,  # wrong cutoff
            "0.5": [105.0, 106.0, 107.0],
        }
    )

    with pytest.raises(ValueError, match="do not line up"):
        collect_predictions(full_df, pred_c3_bad, pred_nf, ["DLinear"], cfg, meta)


def test_evaluate_by_horizon_skill_scores():
    cutoff = pd.Timestamp("2022-01-01")
    ds = pd.date_range("2022-01-02", periods=3, freq="D")
    preds = pd.DataFrame(
        {
            "cutoff": [cutoff] * 3,
            "y_true": [10.0, 20.0, 30.0],
            "naive": [0.0, 0.0, 0.0],
            "perfect": [10.0, 20.0, 30.0],
        },
        index=ds,
    )

    df = evaluate_by_horizon(preds, ["naive", "perfect"], horizons=(1, 3))
    assert df.loc[(df["model"] == "naive") & (df["horizon_days"] == 1), "skill_vs_naive"].item() == pytest.approx(0.0)
    assert df.loc[(df["model"] == "perfect") & (df["horizon_days"] == 3), "skill_vs_naive"].item() == pytest.approx(1.0)
