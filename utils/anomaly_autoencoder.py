"""
Autoencoder-based anomaly detection for the Kienstock water level and flow.

Description
-----------
Unsupervised anomaly detection on the daily Kienstock time series (water
level and flow). A sliding-window autoencoder is trained on the *whole*
dataset (no train/test split) to reconstruct windows of the two series.
Windows the model cannot reconstruct well (high reconstruction error) are
unusual compared to the typical behaviour, e.g. floods or very low water.

The reconstruction error is assigned back to every single day (average over
all windows covering that day), separately for level and flow. The days above
a quantile-based threshold are flagged as anomalies and grouped into events.

Usage
-----
    # Install the dependencies (once)
    uv add torch pandas pyarrow numpy matplotlib

    # Run with the default settings (from the project root)
    uv run python anomaly_autoencoder.py

    # Run with custom settings
    uv run python anomaly_autoencoder.py \
        --input data/processed/kienstock_clean.parquet \
        --output data/processed/kienstock_anomalies.parquet \
        --plot data/processed/kienstock_anomalies.png \
        --window 30 --hidden-dim 64 --latent-dim 8 \
        --epochs 100 --batch-size 128 --learning-rate 0.001 \
        --quantile 0.99 --merge-gap-days 3 --seed 42

    # Show all options
    uv run python anomaly_autoencoder.py --help

    # From a Jupyter notebook (file next to the notebook)
    from anomaly_autoencoder import main
    result, events = main(["--epochs", "50", "--quantile", "0.99"])

Output
------
    - Parquet file with one row per day: the original values, the
      reconstruction errors (level, flow, combined score) and the flag
      `is_anomaly`.
    - PNG plot of level, flow and anomaly score with the flagged days.
    - Printed table of the detected anomaly events.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
@dataclass
class Config:
    input_path: str
    output_path: str
    plot_path: str
    window: int
    hidden_dim: int
    latent_dim: int
    epochs: int
    batch_size: int
    learning_rate: float
    quantile: float
    merge_gap_days: int
    seed: int
    feature_columns: tuple = ("level_cm", "flow_m3s")


def parse_args(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(
        description="Autoencoder anomaly detection for Kienstock level and flow."
    )
    parser.add_argument("--input", default="data/processed/kienstock_clean.parquet")
    parser.add_argument("--output", default="data/processed/kienstock_anomalies.parquet")
    parser.add_argument("--plot", default="data/processed/kienstock_anomalies.png")
    parser.add_argument("--window", type=int, default=30, help="window length in days")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.99,
        help="days with a score above this quantile are flagged as anomalies",
    )
    parser.add_argument(
        "--merge-gap-days",
        type=int,
        default=3,
        help="anomalous days at most this far apart are merged into one event",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    return Config(
        input_path=args.input,
        output_path=args.output,
        plot_path=args.plot,
        window=args.window,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        quantile=args.quantile,
        merge_gap_days=args.merge_gap_days,
        seed=args.seed,
    )


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """Load the processed parquet file and make the daily index continuous."""
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    # Missing days become NaN rows, so a window always spans consecutive days.
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="D", name="date")
    df = df.reindex(full_index)

    # The latest day only has a provisional level value.
    if "level_provisional_cm" in df.columns:
        df["level_cm"] = df["level_cm"].fillna(df["level_provisional_cm"])

    return df


def scale_features(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Z-score each feature (NaN-aware). Returns scaled values, mean and std."""
    mean = np.nanmean(values, axis=0)
    std = np.nanstd(values, axis=0)
    return (values - mean) / std, mean, std


# ----------------------------------------------------------------------------
# Windowing
# ----------------------------------------------------------------------------
def make_windows(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Build all sliding windows (stride 1) that contain no missing values.

    Returns
    -------
    windows : array of shape (n_valid_windows, window, n_features)
    starts : array with the start index (day position) of each valid window
    """
    all_windows = np.lib.stride_tricks.sliding_window_view(
        values, window_shape=window, axis=0
    ).transpose(0, 2, 1)

    valid = ~np.isnan(all_windows).any(axis=(1, 2))
    starts = np.flatnonzero(valid)
    windows = np.ascontiguousarray(all_windows[valid], dtype=np.float32)
    return windows, starts


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class WindowAutoencoder(nn.Module):
    """Fully connected autoencoder on flattened (window x features) inputs."""

    def __init__(self, window: int, n_features: int, hidden_dim: int, latent_dim: int):
        super().__init__()
        input_dim = window * n_features
        self.window = window
        self.n_features = n_features

        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        return self.decoder(latent).view(-1, self.window, self.n_features)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def train_model(
    model: WindowAutoencoder, windows: np.ndarray, config: Config, device: torch.device
) -> WindowAutoencoder:
    """Train the autoencoder on all windows (no split) with an MSE loss."""
    dataset = TensorDataset(torch.from_numpy(windows))
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(1, config.epochs + 1):
        epoch_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch)

        if epoch == 1 or epoch % 10 == 0 or epoch == config.epochs:
            print(f"epoch {epoch:4d}/{config.epochs} | loss {epoch_loss / len(windows):.5f}")

    return model


# ----------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------
@torch.no_grad()
def compute_daily_errors(
    model: WindowAutoencoder,
    windows: np.ndarray,
    starts: np.ndarray,
    n_days: int,
    config: Config,
    device: torch.device,
) -> np.ndarray:
    """
    Squared reconstruction error per day and feature, shape (n_days, n_features).

    Every day lies in up to `window` windows; its error is the mean over all
    windows that cover it. Days not covered by any valid window stay NaN.
    """
    n_features = windows.shape[2]
    error_sum = np.zeros((n_days, n_features))
    error_count = np.zeros(n_days)

    model.eval()
    for batch_start in range(0, len(windows), config.batch_size):
        batch = torch.from_numpy(windows[batch_start : batch_start + config.batch_size])
        batch_starts = starts[batch_start : batch_start + config.batch_size]

        reconstruction = model(batch.to(device)).cpu()
        squared_error = ((reconstruction - batch) ** 2).numpy()  # (b, window, f)

        # starts are unique, so fancy-index accumulation is safe per offset
        for offset in range(config.window):
            error_sum[batch_starts + offset] += squared_error[:, offset, :]
            error_count[batch_starts + offset] += 1

    with np.errstate(invalid="ignore", divide="ignore"):
        daily_error = error_sum / error_count[:, None]
    daily_error[error_count == 0] = np.nan
    return daily_error


def build_result(
    df: pd.DataFrame, daily_error: np.ndarray, config: Config
) -> tuple[pd.DataFrame, float]:
    """Combine data, errors and the anomaly flag into one result table."""
    result = df[list(config.feature_columns)].copy()
    result["error_level"] = daily_error[:, 0]
    result["error_flow"] = daily_error[:, 1]
    result["anomaly_score"] = daily_error.mean(axis=1)  # NaN where not scored

    threshold = float(np.nanquantile(result["anomaly_score"], config.quantile))
    result["is_anomaly"] = result["anomaly_score"] > threshold

    # Carry over the data-quality flags so flagged days can be checked.
    for column in ("level_imputed", "level_masked", "provisional"):
        if column in df.columns:
            result[column] = df[column].astype("boolean").fillna(False).astype(bool)

    return result, threshold


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def summarise_events(result: pd.DataFrame, merge_gap_days: int) -> pd.DataFrame:
    """Group flagged days into events (gaps up to `merge_gap_days` are merged)."""
    anomalies = result[result["is_anomaly"]].copy()
    if anomalies.empty:
        return pd.DataFrame()

    anomalies["day"] = anomalies.index
    gap = anomalies["day"].diff() > pd.Timedelta(days=merge_gap_days)
    event_id = gap.cumsum()

    events = anomalies.groupby(event_id).agg(
        start=("day", "min"),
        end=("day", "max"),
        n_flagged_days=("day", "size"),
        max_level_cm=("level_cm", "max"),
        min_level_cm=("level_cm", "min"),
        max_flow_m3s=("flow_m3s", "max"),
        peak_score=("anomaly_score", "max"),
    )
    return events.sort_values("peak_score", ascending=False).reset_index(drop=True)


def plot_result(result: pd.DataFrame, threshold: float, path: str) -> None:
    """Plot level, flow and anomaly score with the flagged days highlighted."""
    flagged = result[result["is_anomaly"]]
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

    for axis, column, label in (
        (axes[0], "level_cm", "Water level [cm]"),
        (axes[1], "flow_m3s", "Flow [m³/s]"),
    ):
        axis.plot(result.index, result[column], lw=0.6, color="tab:blue")
        axis.scatter(flagged.index, flagged[column], s=6, color="tab:red", label="anomaly")
        axis.set_ylabel(label)
    axes[0].legend(loc="upper right")

    axes[2].plot(result.index, result["anomaly_score"], lw=0.6, color="tab:gray")
    axes[2].axhline(threshold, color="tab:red", ls="--", label=f"threshold = {threshold:.3f}")
    axes[2].set_ylabel("Anomaly score")
    axes[2].set_yscale("log")
    axes[2].legend(loc="upper right")

    fig.suptitle("Kienstock - autoencoder anomaly detection")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = parse_args(argv)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = get_device()
    print(f"device: {device}")

    df = load_data(config.input_path)
    values = df[list(config.feature_columns)].to_numpy(dtype=float)
    scaled_values, _, _ = scale_features(values)

    windows, starts = make_windows(scaled_values, config.window)
    print(
        f"days: {len(df)} | valid windows: {len(windows)} "
        f"(skipped windows with NaN: {len(df) - config.window + 1 - len(windows)})"
    )

    model = WindowAutoencoder(
        window=config.window,
        n_features=windows.shape[2],
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
    )
    model = train_model(model, windows, config, device)

    daily_error = compute_daily_errors(model, windows, starts, len(df), config, device)
    result, threshold = build_result(df, daily_error, config)

    n_flagged = int(result["is_anomaly"].sum())
    print(f"threshold ({config.quantile:.3f} quantile): {threshold:.4f}")
    print(f"flagged days: {n_flagged} of {result['anomaly_score'].notna().sum()} scored")

    events = summarise_events(result, config.merge_gap_days)
    if not events.empty:
        print("\nTop anomaly events (by peak score):")
        print(events.head(20).to_string())

    Path(config.output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(config.output_path)
    plot_result(result, threshold, config.plot_path)
    print(f"\nsaved: {config.output_path}\nsaved: {config.plot_path}")
    return result, events


if __name__ == "__main__":
    main()
