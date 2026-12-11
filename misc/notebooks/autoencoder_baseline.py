"""
Window-based autoencoder anomaly-detection baseline.

Provides a lightweight LSTM or 1D-convolutional autoencoder baseline for
time series anomaly detection: slice the series into overlapping windows,
train the autoencoder to reconstruct them, and flag timesteps whose
reconstruction error exceeds a calibrated threshold.

Follows the same fit -> calibrate -> predict -> evaluate -> plot pipeline
shape as the sliding-window Isolation Forest baseline, and its result
dataclasses (`WindowAutoencoderResult`, `WindowAutoencoderPipelineResult`)
are structurally mirrored to the Isolation Forest baseline's
(`SlidingWindowIFResult`, `SlidingWindowIFPipelineResult`): both expose the
same `.scores` / `.is_anomaly` shape, so `plot_baseline_predictions` and
`plot_baseline_comparison` from `isolation_forest_baseline` work for either
baseline without branching. The core functions are duck-typed against
`SeriesLike` (anything exposing a `y` tensor) rather than `SyntheticSeries`
directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from typing import Self


class ClassifierMetrics:
    """Evaluation metrics for a classifier.

    Computes accuracy, macro-averaged precision, recall, F1 score, and a
    confusion matrix from predicted and ground-truth class labels.

    Two construction modes are supported:

    * Constructor — supply full ``y_true`` / ``y_pred`` label tensors directly.
    * :meth:`from_anomaly_indices` — supply the index positions of the positive
      (anomalous) samples as a :class:`torch.Tensor` or :class:`list`; binary
      label vectors are built internally.

    All per-class metrics are macro-averaged over every class that appears in
    either *y_true* or *y_pred*.

    Parameters
    ----------
    y_true : torch.Tensor, shape (n_samples,)
        Ground-truth class labels, dtype ``torch.long``.
    y_pred : torch.Tensor, shape (n_samples,)
        Predicted class labels, dtype ``torch.long``.

    Raises
    ------
    ValueError
        If *y_true* and *y_pred* differ in length, are not 1-D, or are empty.

    Examples
    --------
    >>> import torch
    >>> y_true = torch.tensor([0, 1, 0, 1, 0])
    >>> y_pred = torch.tensor([0, 1, 1, 1, 0])
    >>> m = ClassifierMetrics(y_true, y_pred)
    >>> round(m.accuracy, 2)
    0.8
    >>> m.confusion_matrix
    tensor([[2, 1],
            [0, 2]])
    """

    def __init__(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> None:
        if y_true.ndim != 1 or y_pred.ndim != 1:
            raise ValueError("y_true and y_pred must be 1-D tensors")
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"y_true and y_pred must have the same length, "
                f"got {y_true.shape[0]} and {y_pred.shape[0]}"
            )
        if y_true.numel() == 0:
            raise ValueError("y_true and y_pred must not be empty")

        self._y_true = y_true.long()
        self._y_pred = y_pred.long()
        self._classes: torch.Tensor = torch.cat([self._y_true, self._y_pred]).unique()
        self._n_classes = int(self._classes.numel())
        self._n_samples = int(self._y_true.numel())

        n = self._n_classes
        true_idx = torch.searchsorted(self._classes, self._y_true)
        pred_idx = torch.searchsorted(self._classes, self._y_pred)
        self._cm: torch.Tensor = torch.bincount(
            true_idx * n + pred_idx, minlength=n * n
        ).reshape(n, n)

    @classmethod
    def from_anomaly_indices(
        cls,
        n_samples: int,
        true_indices: torch.Tensor | list[int],
        pred_indices: torch.Tensor | list[int],
    ) -> Self:
        """Create metrics from anomaly index positions.

        Both *true_indices* and *pred_indices* specify the positions of the
        positive (anomaly) class.  Binary label vectors of length *n_samples*
        are constructed: ``0`` for normal and ``1`` for anomalous.

        Parameters
        ----------
        n_samples : int
            Total number of samples.
        true_indices : torch.Tensor or list[int]
            Index positions of the true anomalies.
        pred_indices : torch.Tensor or list[int]
            Index positions of the predicted anomalies.

        Returns
        -------
        ClassifierMetrics
            Backed by binary label vectors derived from the index positions.

        Raises
        ------
        ValueError
            If *n_samples* is not positive or any index is outside
            ``[0, n_samples)``.

        Examples
        --------
        >>> import torch
        >>> m = ClassifierMetrics.from_anomaly_indices(
        ...     n_samples=5,
        ...     true_indices=[1, 3],
        ...     pred_indices=torch.tensor([1, 2]),
        ... )
        >>> round(m.accuracy, 2)
        0.6
        """
        if n_samples <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}")

        true_t = (
            torch.as_tensor(true_indices, dtype=torch.long)
            if isinstance(true_indices, list)
            else true_indices.long()
        )
        pred_t = (
            torch.as_tensor(pred_indices, dtype=torch.long)
            if isinstance(pred_indices, list)
            else pred_indices.long()
        )

        for name, idx in [("true_indices", true_t), ("pred_indices", pred_t)]:
            if idx.numel() > 0 and (int(idx.min()) < 0 or int(idx.max()) >= n_samples):
                raise ValueError(f"{name} contains values outside [0, {n_samples})")

        y_true = torch.zeros(n_samples, dtype=torch.long)
        y_pred = torch.zeros(n_samples, dtype=torch.long)
        if true_t.numel() > 0:
            y_true[true_t] = 1
        if pred_t.numel() > 0:
            y_pred[pred_t] = 1

        return cls(y_true, y_pred)

    @property
    def accuracy(self) -> float:
        """Fraction of correctly classified samples.

        Returns
        -------
        float
            Accuracy in ``[0, 1]``.
        """
        return float((self._y_true == self._y_pred).sum()) / self._n_samples

    @property
    def precision(self) -> float:
        """Macro-averaged precision across all classes.

        Precision for class *c* is ``TP_c / (TP_c + FP_c)``.  Classes with
        no predicted samples contribute ``0``.

        Returns
        -------
        float
            Macro-averaged precision in ``[0, 1]``.
        """
        values: list[float] = []
        for i in range(self._n_classes):
            tp = float(self._cm[i, i])
            denom = float(self._cm[:, i].sum())
            values.append(tp / denom if denom > 0.0 else 0.0)
        return sum(values) / len(values)

    @property
    def recall(self) -> float:
        """Macro-averaged recall across all classes.

        Recall for class *c* is ``TP_c / (TP_c + FN_c)``.  Classes with no
        true samples contribute ``0``.

        Returns
        -------
        float
            Macro-averaged recall in ``[0, 1]``.
        """
        values: list[float] = []
        for i in range(self._n_classes):
            tp = float(self._cm[i, i])
            denom = float(self._cm[i, :].sum())
            values.append(tp / denom if denom > 0.0 else 0.0)
        return sum(values) / len(values)

    @property
    def f1_score(self) -> float:
        """Macro-averaged F1 score across all classes.

        F1 for class *c* is the harmonic mean of its precision and recall.
        Classes where both are ``0`` contribute ``0``.

        Returns
        -------
        float
            Macro-averaged F1 score in ``[0, 1]``.
        """
        values: list[float] = []
        for i in range(self._n_classes):
            tp = float(self._cm[i, i])
            col_sum = float(self._cm[:, i].sum())
            row_sum = float(self._cm[i, :].sum())
            p = tp / col_sum if col_sum > 0.0 else 0.0
            r = tp / row_sum if row_sum > 0.0 else 0.0
            denom = p + r
            values.append(2.0 * p * r / denom if denom > 0.0 else 0.0)
        return sum(values) / len(values)

    @property
    def confusion_matrix(self) -> torch.Tensor:
        """Confusion matrix of shape ``(n_classes, n_classes)``.

        Entry ``[i, j]`` counts samples whose true class is ``classes[i]``
        and predicted class is ``classes[j]``, where *classes* are the sorted
        unique labels seen across *y_true* and *y_pred*.

        Returns
        -------
        torch.Tensor, shape (n_classes, n_classes)
            Confusion matrix, dtype ``torch.long``.
        """
        return self._cm.clone()



class SeriesLike(Protocol):
    """Structural type for objects exposing a 1-D `y` tensor of values.

    Lets the window-autoencoder functions operate on a `SyntheticSeries`,
    a `SyntheticSeries.split(...)` partition, or any lightweight stand-in
    exposing the same `y` attribute, without depending on
    `SyntheticSeries` internals.
    """

    y: torch.Tensor


@dataclass
class FittedWindowAutoencoder:
    """A trained window autoencoder, plus everything needed to score new series.

    Attributes
    ----------
    model : torch.nn.Module
        The trained autoencoder (an `_LSTMAutoencoder` or
        `_ConvAutoencoder` instance).
    window_size : int
        Number of timesteps per window (`W`) the model was trained on.
    stride : int
        Default step size between window start positions, used for both
        training and scoring unless overridden.
    model_type : {"lstm", "conv"}
        Which architecture `model` is.
    mean, std : float
        Training-set mean/std used to z-score normalize any series before
        windowing. The same values are reused at scoring time so scores
        stay comparable across splits.
    device : torch.device
        Device `model`'s parameters live on.
    threshold : float or None
        Score threshold used to binarize predictions. `None` until
        `calibrate_autoencoder_threshold` is called or a threshold is
        passed explicitly to `predict_window_autoencoder`.
    """

    model: nn.Module
    window_size: int
    stride: int
    model_type: Literal["lstm", "conv"]
    mean: float
    std: float
    device: torch.device
    threshold: float | None = None


@dataclass
class WindowAutoencoderResult:
    """Window-autoencoder predictions for a single split.

    Structurally mirrors `SlidingWindowIFResult` (same field names and
    shapes), so both baselines' results can be passed interchangeably to
    `plot_baseline_predictions` / `plot_baseline_comparison`.

    Attributes
    ----------
    scores : torch.Tensor
        Per-timestep reconstruction-error scores, shape ``(n,)``. Higher
        means more anomalous.
    is_anomaly : torch.Tensor
        Boolean per-timestep predictions, shape ``(n,)``, obtained by
        thresholding `scores`.
    window_size : int
        Number of timesteps per window (`W`) used to build `scores`.
    stride : int
        Step size used to slide the window across the series.
    threshold : float
        Reconstruction-error threshold used to binarize `scores` into
        `is_anomaly`.
    """

    scores: torch.Tensor
    is_anomaly: torch.Tensor
    window_size: int
    stride: int
    threshold: float


@dataclass
class WindowAutoencoderPipelineResult:
    """End-to-end train/val/test results for the window-autoencoder baseline.

    Structurally mirrors `SlidingWindowIFPipelineResult`.

    Attributes
    ----------
    model : FittedWindowAutoencoder
        The trained model, including the threshold calibrated on `val`.
    train : WindowAutoencoderResult
        Predictions on the training split (mainly useful as a sanity
        check; the model has seen this data).
    val : WindowAutoencoderResult
        Predictions on the validation split used for threshold
        calibration.
    test : WindowAutoencoderResult
        Predictions on the held-out test split -- use this for the actual
        benchmark comparison against your own method.
    """

    model: FittedWindowAutoencoder
    train: WindowAutoencoderResult
    val: WindowAutoencoderResult
    test: WindowAutoencoderResult


# ---------- Internal Helpers ----------


class _LSTMAutoencoder(nn.Module):
    """Sequence-to-sequence LSTM autoencoder for fixed-length windows."""

    def __init__(
        self,
        window_size: int,
        n_features: int = 1,
        hidden_size: int = 32,
        num_layers: int = 1,
    ) -> None:
        """Build the encoder/decoder LSTMs and the output projection."""
        super().__init__()
        self.window_size = window_size
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_layer = nn.Linear(hidden_size, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct a batch of windows, shape (batch, window_size, n_features)."""
        _, (h_n, _) = self.encoder(x)
        latent = h_n[-1].unsqueeze(1).repeat(1, self.window_size, 1)
        decoded, _ = self.decoder(latent)
        reconstruction: torch.Tensor = self.output_layer(decoded)
        return reconstruction


class _ConvAutoencoder(nn.Module):
    """1D convolutional autoencoder for fixed-length windows."""

    def __init__(
        self,
        window_size: int,
        n_features: int = 1,
        hidden_channels: int = 16,
        latent_channels: int = 8,
    ) -> None:
        """Build the strided-conv encoder and transposed-conv decoder."""
        super().__init__()
        self.window_size = window_size
        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, hidden_channels, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(
                hidden_channels, latent_channels, kernel_size=5, stride=2, padding=2
            ),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(
                latent_channels,
                hidden_channels,
                kernel_size=5,
                stride=2,
                padding=2,
                output_padding=1,
            ),
            nn.ReLU(),
            nn.ConvTranspose1d(
                hidden_channels,
                n_features,
                kernel_size=5,
                stride=2,
                padding=2,
                output_padding=1,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct a batch of windows, shape (batch, window_size, n_features)."""
        x_t = x.transpose(1, 2)
        latent = self.encoder(x_t)
        decoded = self.decoder(latent)
        if decoded.shape[-1] != self.window_size:
            # Guards against off-by-one output lengths for window sizes that
            # aren't a clean multiple of the encoder's total stride (4).
            decoded = F.interpolate(
                decoded, size=self.window_size, mode="linear", align_corners=False
            )
        reconstruction: torch.Tensor = decoded.transpose(1, 2)
        return reconstruction


def _build_model(
    model_type: Literal["lstm", "conv"], window_size: int, model_kwargs: dict[str, Any]
) -> nn.Module:
    """Instantiate the requested lightweight window-autoencoder architecture."""
    if model_type == "lstm":
        return _LSTMAutoencoder(window_size=window_size, **model_kwargs)
    if model_type == "conv":
        return _ConvAutoencoder(window_size=window_size, **model_kwargs)
    raise ValueError(f"model_type must be 'lstm' or 'conv', got {model_type!r}.")


def _make_windows(
    y: torch.Tensor, window_size: int, stride: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice a 1-D tensor into overlapping fixed-length windows.

    Parameters
    ----------
    y : torch.Tensor
        Series values to window, shape ``(T,)``.
    window_size : int
        Number of timesteps per window (`W`).
    stride : int
        Step size between consecutive window start positions.

    Returns
    -------
    windows : torch.Tensor
        Overlapping windows with a trailing feature dimension of size 1
        (univariate), shape ``(n_windows, window_size, 1)``.
    starts : torch.Tensor
        Start index (into `y`) of each window, in increasing order, shape
        ``(n_windows,)``. The final window is always anchored at
        ``len(y) - window_size`` so every timestep is covered by at least
        one window, even where that breaks strict `stride` spacing at the
        tail.

    Raises
    ------
    ValueError
        If `window_size` exceeds `len(y)`, or `window_size`/`stride` are
        not positive.
    """
    t_len = y.shape[0]
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive integers.")
    if window_size > t_len:
        raise ValueError(
            f"window_size={window_size} cannot exceed the series length {t_len}."
        )

    last_start = t_len - window_size
    windows = y.unfold(0, window_size, stride)
    starts = torch.arange(0, last_start + 1, stride)

    if int(starts[-1]) != last_start:
        tail = y[last_start : last_start + window_size].unsqueeze(0)
        windows = torch.cat([windows, tail], dim=0)
        starts = torch.cat([starts, torch.tensor([last_start])])

    return windows.unsqueeze(-1), starts


def _aggregate_window_scores(
    window_errors: torch.Tensor,
    starts: torch.Tensor,
    series_length: int,
    window_size: int,
) -> torch.Tensor:
    """Average per-window reconstruction errors into a per-timestep score.

    Every timestep's score is the mean squared reconstruction error over
    all windows that cover it (an overlap-average). With ``stride=1``
    every interior timestep is covered by up to `window_size` windows;
    boundary timesteps are covered by fewer, but always at least one
    (see `_make_windows`).

    Parameters
    ----------
    window_errors : torch.Tensor
        Per-window, per-position squared reconstruction error, shape
        ``(n_windows, window_size)``.
    starts : torch.Tensor
        Start index of each window, as returned by `_make_windows`, shape
        ``(n_windows,)``.
    series_length : int
        Total number of timesteps `T` in the original series.
    window_size : int
        Number of timesteps per window (`W`).

    Returns
    -------
    torch.Tensor
        Per-timestep anomaly score `e_t`, shape ``(series_length,)``.
    """
    score_sum = torch.zeros(series_length, dtype=window_errors.dtype)
    coverage = torch.zeros(series_length, dtype=window_errors.dtype)
    for row, start in zip(window_errors, starts.tolist(), strict=True):
        end = start + window_size
        score_sum[start:end] += row
        coverage[start:end] += 1.0
    return score_sum / coverage


def _resolve_device(device: str | torch.device | None) -> torch.device:
    """Resolve the requested device, defaulting to CUDA when available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _as_clean_float_series(y: torch.Tensor, context: str) -> torch.Tensor:
    """Cast to float32 and reject NaNs (e.g. from `add_dropout(mode="nan")`)."""
    y = torch.as_tensor(y, dtype=torch.float32)
    if torch.isnan(y).any():
        raise ValueError(
            f"{context}.y contains NaN values (e.g. from "
            "add_dropout(mode='nan')); fill or drop them before use."
        )
    return y


# ---------- Fit / calibrate / predict / evaluate / plot pipeline ----------


def fit_window_autoencoder(
    train_series: SeriesLike,
    window_size: int = 32,
    stride: int = 1,
    model_type: Literal["lstm", "conv"] = "lstm",
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    model_kwargs: dict[str, Any] | None = None,
    device: str | torch.device | None = None,
    random_state: int | None = None,
) -> FittedWindowAutoencoder:
    """Train a lightweight LSTM or 1D-conv autoencoder on overlapping windows.

    The series is z-scored using its own mean/std, sliced into overlapping
    windows of length `window_size`, and the autoencoder is trained with
    Adam + MSE loss to reconstruct each window.

    Parameters
    ----------
    train_series : SeriesLike
        Series to train on, typically a `SyntheticSeries.split(...)`'s
        `.train` segment. Only `train_series.y` is used.
    window_size : int, default 32
        Number of timesteps per window (`W`).
    stride : int, default 1
        Step size between window start positions used to build the
        training set, and the default stride used later for scoring.
    model_type : {"lstm", "conv"}, default "lstm"
        Autoencoder architecture: an LSTM encoder-decoder, or a strided
        1D-convolutional encoder-decoder.
    epochs : int, default 30
        Number of full passes over the training windows.
    batch_size : int, default 64
        Mini-batch size.
    learning_rate : float, default 1e-3
        Adam learning rate.
    model_kwargs : dict, optional
        Extra keyword arguments forwarded to the underlying architecture,
        e.g. `hidden_size`/`num_layers` for `"lstm"`, or
        `hidden_channels`/`latent_channels` for `"conv"`.
    device : str or torch.device, optional
        Device to train on. Defaults to CUDA if available, else CPU.
    random_state : int, optional
        Seed passed to `torch.manual_seed` before building/training the
        model, for reproducibility.

    Returns
    -------
    FittedWindowAutoencoder
        The trained model plus the normalization stats and settings
        needed to score new series with it, with `threshold` unset --
        call `calibrate_autoencoder_threshold` next.

    Raises
    ------
    ValueError
        If `train_series.y` contains NaN values, or if `window_size`
        exceeds the length of `train_series.y`.

    Examples
    --------
    >>> fitted = fit_window_autoencoder(
    ...     splits.train, window_size=32, epochs=5, random_state=0
    ... )
    >>> fitted.model_type
    'lstm'
    """
    if random_state is not None:
        torch.manual_seed(random_state)

    resolved_device = _resolve_device(device)
    y = _as_clean_float_series(train_series.y, "train_series")

    mean = float(y.mean())
    std = float(y.std())
    if not math.isfinite(std) or std == 0.0:
        std = 1.0
    y_norm = (y - mean) / std

    windows, _ = _make_windows(y_norm, window_size, stride)
    model = _build_model(model_type, window_size, model_kwargs or {})
    model.to(resolved_device)

    loader = DataLoader(TensorDataset(windows), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            batch = batch.to(resolved_device)
            optimizer.zero_grad()
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            loss.backward()
            optimizer.step()

    return FittedWindowAutoencoder(
        model=model,
        window_size=window_size,
        stride=stride,
        model_type=model_type,
        mean=mean,
        std=std,
        device=resolved_device,
    )


def score_window_autoencoder(
    fitted: FittedWindowAutoencoder,
    series: SeriesLike,
    stride: int | None = None,
) -> torch.Tensor:
    """Compute the per-timestep reconstruction-error score `e_t = (x_t - x̂_t)^2`.

    Slices `series.y` into overlapping windows (z-scored with the
    training mean/std stored on `fitted`), reconstructs each window with
    `fitted.model`, and averages the squared reconstruction error of every
    window covering a given timestep into a single per-timestep score.

    Parameters
    ----------
    fitted : FittedWindowAutoencoder
        A model returned by `fit_window_autoencoder`.
    series : SeriesLike
        Series to score. Only `series.y` is used.
    stride : int, optional
        Window stride to use when scoring. Defaults to `fitted.stride`.

    Returns
    -------
    torch.Tensor
        Per-timestep reconstruction-error score, on CPU, shape ``(T,)``.
        Higher means more anomalous. Unthresholded -- use
        `predict_window_autoencoder` for boolean predictions.

    Raises
    ------
    ValueError
        If `series.y` contains NaN values, or if `fitted.window_size`
        exceeds the length of `series.y`.
    """
    y = _as_clean_float_series(series.y, "series")
    effective_stride = fitted.stride if stride is None else stride

    y_norm = (y - fitted.mean) / fitted.std
    windows, starts = _make_windows(y_norm, fitted.window_size, effective_stride)

    fitted.model.eval()
    with torch.no_grad():
        windows_on_device = windows.to(fitted.device)
        reconstruction = fitted.model(windows_on_device)
        per_position_error = (
            F.mse_loss(reconstruction, windows_on_device, reduction="none")
            .squeeze(-1)
            .cpu()
        )

    return _aggregate_window_scores(
        per_position_error, starts, y.shape[0], fitted.window_size
    )


def calibrate_autoencoder_threshold(
    fitted: FittedWindowAutoencoder,
    calibration_series: SeriesLike,
    percentile: float = 98.0,
    stride: int | None = None,
) -> float:
    """Pick a decision threshold from a percentile of calibration-split scores.

    Updates `fitted.threshold` in place.

    Parameters
    ----------
    fitted : FittedWindowAutoencoder
        A model returned by `fit_window_autoencoder`.
    calibration_series : SeriesLike
        Series to compute scores on, typically the (mostly anomaly-free)
        validation split.
    percentile : float, default 98.0
        Percentile in ``[0, 100]`` of the per-timestep reconstruction-error
        scores to use as the threshold.
    stride : int, optional
        Window stride to use when scoring `calibration_series`. Defaults
        to `fitted.stride`.

    Returns
    -------
    float
        The `percentile`-th percentile of the calibration scores (also
        stored on `fitted.threshold`).

    Raises
    ------
    ValueError
        If `percentile` is not in ``[0, 100]``.
    """
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentile must be in [0, 100], got {percentile}")

    scores = score_window_autoencoder(fitted, calibration_series, stride=stride)
    threshold = float(torch.quantile(scores, percentile / 100.0))
    fitted.threshold = threshold
    return threshold


def predict_window_autoencoder(
    fitted: FittedWindowAutoencoder,
    series: SeriesLike,
    threshold: float | None = None,
    stride: int | None = None,
) -> WindowAutoencoderResult:
    """Score `series` and threshold it into boolean anomaly predictions.

    Parameters
    ----------
    fitted : FittedWindowAutoencoder
        A model returned by `fit_window_autoencoder`.
    series : SeriesLike
        Series to score and threshold, e.g. `splits.test`.
    threshold : float, optional
        Overrides `fitted.threshold` for this call. If neither is set, a
        `ValueError` is raised.
    stride : int, optional
        Window stride to use when scoring `series`. Defaults to
        `fitted.stride`.

    Returns
    -------
    WindowAutoencoderResult
        Per-timestep scores and boolean predictions for `series`.

    Raises
    ------
    ValueError
        If no threshold is available (neither `fitted.threshold` nor the
        `threshold` argument is set).
    """
    scores = score_window_autoencoder(fitted, series, stride=stride)
    resolved_threshold = threshold if threshold is not None else fitted.threshold
    if resolved_threshold is None:
        raise ValueError(
            "No threshold available; call `calibrate_autoencoder_threshold` "
            "first or pass `threshold` explicitly."
        )
    is_anomaly = scores > resolved_threshold

    return WindowAutoencoderResult(
        scores=scores,
        is_anomaly=is_anomaly,
        window_size=fitted.window_size,
        stride=fitted.stride if stride is None else stride,
        threshold=float(resolved_threshold),
    )


def run_window_autoencoder_baseline(
    train_series: SeriesLike,
    calibration_series: SeriesLike,
    test_series: SeriesLike,
    window_size: int = 32,
    stride: int = 1,
    model_type: Literal["lstm", "conv"] = "lstm",
    percentile: float = 98.0,
    epochs: int = 30,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    model_kwargs: dict[str, Any] | None = None,
    device: str | torch.device | None = None,
    random_state: int | None = None,
) -> WindowAutoencoderPipelineResult:
    """Fit, calibrate, and predict a window autoencoder baseline in one call.

    Fits on `train_series`, calibrates a threshold on
    `calibration_series`, then scores all three splits. This is the usual
    entry point for benchmarking; use `.test` for the actual comparison
    against your own method.

    Parameters
    ----------
    train_series, calibration_series, test_series : SeriesLike
        Typically a `SyntheticSeries.split(...)`'s `.train`, `.val`, and
        `.test` segments respectively. `calibration_series` should be
        (mostly) anomaly-free, since the threshold is a percentile of its
        reconstruction-error scores.
    window_size : int, default 32
        Number of timesteps per window (`W`).
    stride : int, default 1
        Step size between window start positions, used for training and
        for scoring every series.
    model_type : {"lstm", "conv"}, default "lstm"
        Autoencoder architecture.
    percentile : float, default 98.0
        Percentile of the calibration scores used as the decision
        threshold (e.g. 98.0 flags the top ~2% most anomalous timesteps
        of `calibration_series`).
    epochs, batch_size, learning_rate : optional
        Training hyperparameters, forwarded to `fit_window_autoencoder`.
    model_kwargs : dict, optional
        Extra keyword arguments forwarded to the underlying architecture.
    device : str or torch.device, optional
        Device to train and score on. Defaults to CUDA if available, else
        CPU.
    random_state : int, optional
        Seed for `torch.manual_seed` before training, for reproducibility.

    Returns
    -------
    WindowAutoencoderPipelineResult
        Fitted model (with its calibrated threshold) plus predictions for
        `train_series`, `calibration_series`, and `test_series`.

    Examples
    --------
    >>> splits = series.split((0.5, 0.25, 0.25))
    >>> result = run_window_autoencoder_baseline(
    ...     splits.train, splits.val, splits.test, window_size=32, epochs=5
    ... )
    >>> metrics = evaluate_window_autoencoder(splits.test, result.test.is_anomaly)
    """
    fitted = fit_window_autoencoder(
        train_series,
        window_size=window_size,
        stride=stride,
        model_type=model_type,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        model_kwargs=model_kwargs,
        device=device,
        random_state=random_state,
    )
    calibrate_autoencoder_threshold(fitted, calibration_series, percentile=percentile)

    return WindowAutoencoderPipelineResult(
        model=fitted,
        train=predict_window_autoencoder(fitted, train_series),
        val=predict_window_autoencoder(fitted, calibration_series),
        test=predict_window_autoencoder(fitted, test_series),
    )


def evaluate_window_autoencoder(
    series: SyntheticSeries, pred_is_anomaly: torch.Tensor
) -> ClassifierMetrics:
    """Score a boolean anomaly prediction against ground truth.

    Thin convenience wrapper around `ClassifierMetrics`, using
    `series.label` as the ground truth.

    Parameters
    ----------
    series : SyntheticSeries
        The series `pred_is_anomaly` was computed on.
    pred_is_anomaly : torch.Tensor
        Boolean (or 0/1) per-timestep predictions, e.g.
        `result.is_anomaly` from `predict_window_autoencoder`, shape
        ``(T,)``.

    Returns
    -------
    ClassifierMetrics
        Accuracy, macro-precision/recall/F1, and confusion matrix.
    """
    return ClassifierMetrics(series.label, pred_is_anomaly.long())
