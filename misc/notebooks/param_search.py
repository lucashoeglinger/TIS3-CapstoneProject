"""Validation-set hyperparameter search for the two baseline benchmarks.

Both search functions follow the same fit -> calibrate -> predict -> evaluate
shape used everywhere else in this project: try each candidate combination,
fit on `train`, calibrate a threshold on `val`, score `val` with
`evaluate_predictions`, and rank combinations by the resulting metric.

They operate on anything exposing `.y`/`.is_anomaly` (`ArrayLike` /
`SeriesLike` in the two baseline modules), so `train`/`val` can be the raw
`SyntheticSeries` splits, or the ALTx `ScoreSplit` stand-ins built in
`BasicCalculations.py` -- the same search code tunes either benchmark on
either input space.

Selection is always done on `val`; `test` should stay untouched until the
final, chosen configuration is evaluated once, to avoid leaking test
information into model selection.
"""

from __future__ import annotations

import itertools
import numpy as np
import torch

from dataclasses import dataclass, field
from typing import Any

from autoencoder_baseline import (
    SeriesLike,
    calibrate_autoencoder_threshold,
    fit_window_autoencoder,
    predict_window_autoencoder,
)

ArrayLike = torch.Tensor | np.ndarray | Any

DEFAULT_AE_FIT_GRID: dict[str, list[Any]] = {
    "window_size": [16, 32, 64],
    "model_type": ["lstm", "conv"],
}

DEFAULT_AE_PERCENTILE_GRID: list[float] = [95.0, 97.0, 98.0, 99.0]

# Standard RLK parameters for ALTx optimization
DEFAULT_RLKS = [
    (11, 6, 1), (11, 6, 2), (11, 6, 3), (11, 6, 4), (11, 6, 5), (11, 6, 7), (11, 6, 9),
    (13, 7, 1), (13, 7, 2), (13, 7, 3), (13, 7, 4), (13, 7, 5), (13, 7, 7),
    (9, 5, 1),  (9, 5, 2),  (9, 5, 3),  (9, 5, 4),  (9, 5, 5),
    (21, 11, 1), (21, 11, 2), (21, 11, 3), (21, 11, 4), (21, 11, 5),
    (393, 50, 1), (393, 50, 2), (393, 50, 3), (393, 50, 4), (393, 50, 5),
    (49, 25, 1), (49, 25, 2), (49, 25, 3), (49, 25, 4), (49, 25, 5),
]


@dataclass
class SearchResult:
    """One evaluated hyperparameter combination.

    Attributes
    ----------
    params : dict[str, Any]
        The keyword arguments that produced `metrics`.
    metrics : dict[str, float]
        Full `evaluate_predictions` output (`precision`, `recall`, `f1`)
        for this combination, computed on `val`.
    score : float
        The single metric (`metrics[metric]`) used to rank combinations.
    """

    params: dict[str, Any]
    metrics: dict[str, float]
    score: float


@dataclass
class SearchSummary:
    """Full leaderboard from a hyperparameter search, best combination first.

    Attributes
    ----------
    best_params : dict[str, Any]
        The highest-scoring combination's keyword arguments -- feed these
        straight into `fit_sliding_window_isolation_forest` /
        `fit_window_autoencoder` (plus, for the autoencoder, `percentile`
        into `calibrate_autoencoder_threshold`) to refit on `train` and
        finally score `test`.
    best_metrics : dict[str, float]
        `evaluate_predictions` output for `best_params`, on `val`.
    leaderboard : list[SearchResult]
        Every combination tried, sorted best-to-worst by `score`.
    """

    best_params: dict[str, Any]
    best_metrics: dict[str, float]
    leaderboard: list[SearchResult] = field(default_factory=list)


def print_leaderboard(summary: SearchSummary, title: str, top_n: int = 3) -> None:
    """Print the top `top_n` entries of a `SearchSummary` as a table.

    Parameters
    ----------
    summary : SearchSummary
        Result of `optimize_isolation_forest` / `optimize_window_autoencoder`.
    title : str
        Heading printed above the table.
    top_n : int, default 10
        Number of leaderboard rows to print, best first.
    """
    rows = summary.leaderboard[:top_n]
    if not rows:
        return

    # Pre-format rows to measure actual text lengths
    formatted_rows = []
    for rank, result in enumerate(rows, start=1):
        param_str = ", ".join(f"{k}={v}" for k, v in result.params.items())
        metric_str = ", ".join(f"{k}={v:.4f}" for k, v in result.metrics.items())
        marker = "*" if rank == 1 else " "
        formatted_rows.append((marker, rank, param_str, metric_str))

    # Calculate optimal column width dynamically with a 4-space padding
    param_col_width = max(len(p) for _, _, p, _ in formatted_rows) + 4

    # Adjust total width dynamically to fit content cleanly
    row_len = 1 + 1 + 4 + param_col_width + len(formatted_rows[0][3])
    width = max(row_len, len(f"PARAMETER SEARCH: {title}") + 8)
    
    print("=" * width)
    print(f"PARAMETER SEARCH: {title}".center(width))
    print("=" * width)
    for marker, rank, param_str, metric_str in formatted_rows:
        print(f"{marker} #{rank:<3} {param_str:<{param_col_width}}{metric_str}")
    print("-" * width)


def evaluate_predictions(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    point_adjust: bool = False,
) -> dict[str, float]:
    """Compute precision, recall, and F1 of anomaly predictions.

    Parameters
    ----------
    y_true : torch.Tensor, np.ndarray, or object with a ``.is_anomaly`` attribute
        Ground-truth boolean labels, or a series exposing them via
        ``.is_anomaly``.
    y_pred : torch.Tensor or np.ndarray
        Predicted boolean labels, e.g. ``SlidingWindowIFResult.is_anomaly``.
    point_adjust : bool, default False
        If True, apply the common TSAD "point adjustment": for every
        ground-truth anomaly segment, if at least one point within it was
        flagged, the whole segment counts as detected. This is standard in
        much of the TSAD benchmarking literature but is known to be
        generous to methods with high recall; report both adjusted and
        unadjusted numbers if you use it for a paper-style comparison.

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``"precision"``, ``"recall"``, ``"f1"``.
    """
    true = y_true.is_anomaly if hasattr(y_true, "is_anomaly") else y_true
    true = (
        true.detach().cpu().numpy()
        if isinstance(true, torch.Tensor)
        else np.asarray(true)
    )
    pred = (
        y_pred.detach().cpu().numpy()
        if isinstance(y_pred, torch.Tensor)
        else np.asarray(y_pred)
    )
    true = true.astype(bool)
    pred = pred.astype(bool)

    if point_adjust:
        pred = pred.copy()
        diff = np.diff(true.astype(int), prepend=0, append=0)
        seg_starts = np.where(diff == 1)[0]
        seg_ends = np.where(diff == -1)[0]  # exclusive
        for s, e in zip(seg_starts, seg_ends):
            if pred[s:e].any():
                pred[s:e] = True

    tp = int(np.sum(true & pred))
    fp = int(np.sum(~true & pred))
    fn = int(np.sum(true & ~pred))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def print_metrics_table(
    metric_groups: dict[str, dict[str, float]],
    title: str = "Baseline Model",
) -> None:
    """Print evaluation metrics for standard vs point-adjusted modes of a single model."""
    if not metric_groups:
        return
    headers = list(next(iter(metric_groups.values())).keys())
    header_str = f"{'Method':<16} | " + " | ".join(f"{h.capitalize():>10}" for h in headers)
    table_width = len(header_str)

    top_divider = "=" * table_width
    line_divider = "-" * table_width

    print(top_divider)
    print(f"EVALUATION METRICS: {title}".center(table_width))
    print(top_divider)

    print(header_str)
    print(line_divider)
    for name, metrics_dict in metric_groups.items():
        row = f"{name:<16} | " + " | ".join(f"{metrics_dict[h]:>10.4f}" for h in headers)
        print(row)
    print(line_divider)
        

def _expand_grid(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expand a ``{name: [values]}`` grid into a list of kwarg dicts."""
    names = list(param_grid.keys())
    value_lists = [param_grid[name] for name in names]
    return [dict(zip(names, values)) for values in itertools.product(*value_lists)]


def optimize_window_autoencoder(
    train: SeriesLike,
    val: SeriesLike,
    fit_grid: dict[str, list[Any]] | None = None,
    percentile_grid: list[float] | None = None,
    metric: str = "f1",
    point_adjust: bool = False,
    random_state: int | None = 42,
    verbose: bool = True,
) -> SearchSummary:
    """Grid-search window-autoencoder hyperparameters on `val`.

    `fit_grid` varies architecture/training options that require
    retraining (e.g. ``window_size``, ``model_type``, ``stride``,
    ``epochs``); for every such combination the model is trained *once*,
    then every threshold in `percentile_grid` is calibrated and scored
    against that same fitted model -- retraining is the expensive part,
    recalibrating a percentile threshold is nearly free, so this avoids
    retraining once per threshold.

    Parameters
    ----------
    train : SeriesLike
        Training split, e.g. `train` or the ALTx `train_altx` stand-in.
    val : SeriesLike
        Validation split, used both to calibrate each candidate's
        threshold and to rank candidates.
    fit_grid : dict[str, list[Any]], optional
        Maps `fit_window_autoencoder` keyword argument names (e.g.
        ``"window_size"``, ``"model_type"``, ``"stride"``, ``"epochs"``) to
        lists of candidate values. Defaults to `DEFAULT_AE_FIT_GRID`.
    percentile_grid : list[float], optional
        Candidate values forwarded to `calibrate_autoencoder_threshold`.
        Defaults to `DEFAULT_AE_PERCENTILE_GRID`.
    metric : {"precision", "recall", "f1"}, default "f1"
        Which `evaluate_predictions` key to rank combinations by.
    point_adjust : bool, default False
        Forwarded to `evaluate_predictions` for ranking.
    random_state : int, optional, default 42
        Forwarded to `fit_window_autoencoder` for every combination, so
        only the swept parameters vary between runs.
    verbose : bool, default True
        Print each combination's score as it's evaluated.

    Returns
    -------
    SearchSummary
        Best combination (fit params + ``percentile``) plus the full
        leaderboard.

    Examples
    --------
    >>> summary = optimize_window_autoencoder(train, val)
    >>> print_leaderboard(summary, title="Window autoencoder")
    >>> best = dict(summary.best_params)
    >>> percentile = best.pop("percentile")
    >>> fitted = fit_window_autoencoder(train, **best)
    >>> calibrate_autoencoder_threshold(fitted, val, percentile=percentile)
    """
    grid = fit_grid if fit_grid is not None else DEFAULT_AE_FIT_GRID
    percentiles = (
        percentile_grid if percentile_grid is not None else DEFAULT_AE_PERCENTILE_GRID
    )
    fit_combos = _expand_grid(grid)
    leaderboard: list[SearchResult] = []

    for fit_params in fit_combos:
        fitted = fit_window_autoencoder(train, random_state=random_state, **fit_params)
        for percentile in percentiles:
            calibrate_autoencoder_threshold(fitted, val, percentile=percentile)
            result = predict_window_autoencoder(fitted, val)
            metrics = evaluate_predictions(
                val, result.is_anomaly, point_adjust=point_adjust
            )
            score = metrics[metric]
            params = {**fit_params, "percentile": percentile}
            leaderboard.append(SearchResult(params=params, metrics=metrics, score=score))
            if verbose:
                print(f"  {params} -> {metric}={score:.4f}")

    leaderboard.sort(key=lambda r: r.score, reverse=True)
    best = leaderboard[0]
    return SearchSummary(
        best_params=best.params, best_metrics=best.metrics, leaderboard=leaderboard
    )
