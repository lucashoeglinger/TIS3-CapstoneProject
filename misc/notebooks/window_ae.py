"""
Window autoencoder for *unlabelled* daily time series (e.g. water level).

Idea
----
1. Cut the (scaled) series into overlapping windows of W days.
2. Train a small autoencoder to reconstruct them. It only has a narrow
   bottleneck, so it learns what "normal" windows look like (seasonality,
   typical rises and falls), not every detail.
3. Windows it reconstructs badly are anomalous. The squared reconstruction
   error, averaged over all windows that cover a day, is that day's anomaly score.
4. There are no labels, so for hyper-parameter search we inject *synthetic*
   anomalies (spikes, offsets, flatlines) into the validation part and
   measure how well the score finds them (average precision). This is a proxy,
   not the truth, so always also look at what gets flagged on the real data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import average_precision_score, f1_score


# =============================================================================
# 1. Data: split, scale, window
# =============================================================================
@dataclass
class Split:
    """One chronological part of the series (scaled)."""
    y: np.ndarray            # (N,) the scaled series (level_cm), NaN where missing - NOT a target/label
    t: pd.DatetimeIndex      # (N,) dates
    is_anomaly: np.ndarray   # (N,) bool; all False for real data, filled for injected data

    @property
    def values(self) -> np.ndarray:
        """The scaled water-level series itself (alias of `y`; there is no target column)."""
        return self.y


def make_splits(series: pd.Series, train_end: str, val_end: str):
    """Chronological split + scaling fitted on TRAIN only.

    Returns (train, val, test, (mu, sigma)). Scaling uses median / IQR-based sigma
    so that floods in the training data do not dominate the scale.
    """
    series = series.sort_index().asfreq("D")        # one row per day, gaps become NaN
    tr = series[series.index <= train_end]
    va = series[(series.index > train_end) & (series.index <= val_end)]
    te = series[series.index > val_end]

    mu = float(tr.median())
    sigma = float((tr.quantile(0.75) - tr.quantile(0.25)) / 1.349)  # robust std

    def wrap(s: pd.Series) -> Split:
        y = ((s.values - mu) / sigma).astype(np.float32)
        return Split(y=y, t=s.index, is_anomaly=np.zeros(len(y), dtype=bool))

    return wrap(tr), wrap(va), wrap(te), (mu, sigma)


def make_windows(y: np.ndarray, w: int, stride: int = 1):
    """Overlapping windows (n_windows, w) and their start indices.

    Windows that contain NaN are dropped (we never invent data for training).
    """
    if len(y) < w:
        return np.empty((0, w), dtype=np.float32), np.empty(0, dtype=int)
    starts = np.arange(0, len(y) - w + 1, stride)
    idx = starts[:, None] + np.arange(w)[None, :]
    wins = y[idx]
    ok = ~np.isnan(wins).any(axis=1)
    return wins[ok].astype(np.float32), starts[ok]


# =============================================================================
# 2. Synthetic anomalies (only used to *evaluate* during the search)
# =============================================================================
def inject_anomalies(split: Split, sigma_diff: float, n_events: int = 40, seed: int = 0) -> Split:
    """Return a copy of `split` with synthetic anomalies and a matching is_anomaly mask.

    Magnitudes are expressed in units of `sigma_diff` = std of the daily change
    of the (scaled) training series. That keeps them realistic: a "3 sigma_diff
    spike" is a clearly odd day-to-day jump, not a flood.

    Types: spike (1 day), offset (3-10 days shifted up/down), flatline (3-10 days stuck).
    """
    rng = np.random.default_rng(seed)
    y = split.y.copy()
    mask = np.zeros(len(y), dtype=bool)
    n = len(y)
    margin = 15

    for _ in range(n_events):
        kind = rng.choice(["spike", "offset", "flatline"])
        dur = 1 if kind == "spike" else int(rng.integers(3, 11))
        s = int(rng.integers(margin, n - margin - dur))
        if np.isnan(y[s:s + dur]).any() or mask[s - margin:s + dur + margin].any():
            continue  # do not overlap events or touch gaps
        sign = rng.choice([-1.0, 1.0])
        amp = rng.uniform(3.0, 10.0) * sigma_diff
        if kind == "spike":
            y[s] += sign * amp
        elif kind == "offset":
            y[s:s + dur] += sign * amp
        else:  # flatline: sensor stuck at last good value
            y[s:s + dur] = y[s - 1]
        mask[s:s + dur] = True

    return Split(y=y, t=split.t, is_anomaly=mask)


# =============================================================================
# 3. Model
# =============================================================================
class WindowAE(nn.Module):
    """Plain MLP autoencoder: W -> hidden -> latent -> hidden -> W."""

    def __init__(self, w: int, hidden: int, latent: int, dropout: float):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(w, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, latent),
        )
        self.dec = nn.Sequential(
            nn.Linear(latent, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, w),
        )

    def forward(self, x):
        return self.dec(self.enc(x))


@dataclass
class FittedAE:
    model: WindowAE
    w: int
    device: str
    threshold: float = float("nan")   # set by calibrate_threshold()
    history: tuple = ()               # (train_losses, val_losses)


def _device(device: str | None) -> str:
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def _train_once(model, x_train, x_val, lr, weight_decay, batch_size, max_epochs,
                patience, noise_std, device):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    xt = torch.from_numpy(x_train).to(device)
    xv = torch.from_numpy(x_val).to(device)
    best, best_state, bad = float("inf"), None, 0
    tr_hist, va_hist = [], []

    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        total = 0.0
        for i in range(0, len(xt), batch_size):
            xb = xt[perm[i:i + batch_size]]
            # denoising AE: corrupt the input, reconstruct the CLEAN window
            xin = xb + noise_std * torch.randn_like(xb) if noise_std > 0 else xb
            loss = loss_fn(model(xin), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            v = loss_fn(model(xv), xv).item()
        tr_hist.append(total / len(xt))
        va_hist.append(v)
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    return tr_hist, va_hist


def fit_window_autoencoder(train: Split, val: Split, *, w=30, hidden=64, latent=8,
                           dropout=0.1, lr=1e-3, weight_decay=1e-5, batch_size=256,
                           max_epochs=100, patience=8, noise_std=0.0,
                           trim_frac=0.0, seed=0, device=None) -> FittedAE:
    """Train on train windows, early-stop on the val reconstruction loss.

    trim_frac > 0: after a first fit, drop that fraction of the worst-reconstructed
    TRAIN windows (likely real anomalies the AE would otherwise learn) and refit.
    Early stopping uses `val` as given (real, un-injected data).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _device(device)

    x_tr, _ = make_windows(train.y, w)
    x_va, _ = make_windows(val.y, w)
    model = WindowAE(w, hidden, latent, dropout).to(device)
    hist = _train_once(model, x_tr, x_va, lr, weight_decay, batch_size,
                       max_epochs, patience, noise_std, device)

    if trim_frac > 0:
        model.eval()
        with torch.no_grad():
            xt = torch.from_numpy(x_tr).to(device)
            err = ((model(xt) - xt) ** 2).mean(dim=1).cpu().numpy()
        keep = err <= np.quantile(err, 1 - trim_frac)
        model = WindowAE(w, hidden, latent, dropout).to(device)
        hist = _train_once(model, x_tr[keep], x_va, lr, weight_decay, batch_size,
                           max_epochs, patience, noise_std, device)

    return FittedAE(model=model.eval(), w=w, device=device, history=hist)


# =============================================================================
# 4. Scoring: per-day anomaly score
# =============================================================================
@torch.no_grad()
def score_series(fitted: FittedAE, y: np.ndarray) -> np.ndarray:
    """Per-day anomaly score (N,), NaN where no complete window covers the day.

    Each window gives a squared error for each of its W days; a day's score is
    the mean over all windows covering it. That localises the anomaly to the day
    instead of smearing it over a whole window.
    """
    w = fitted.w
    wins, starts = make_windows(y, w)
    n = len(y)
    if len(wins) == 0:
        return np.full(n, np.nan, dtype=np.float32)

    x = torch.from_numpy(wins).to(fitted.device)
    fitted.model.eval()
    err = ((fitted.model(x) - x) ** 2).cpu().numpy()      # (n_windows, w)

    acc = np.zeros(n, dtype=np.float64)
    cnt = np.zeros(n, dtype=np.float64)
    for k, s in enumerate(starts):
        acc[s:s + w] += err[k]
        cnt[s:s + w] += 1
    score = np.full(n, np.nan, dtype=np.float32)
    ok = cnt > 0
    score[ok] = acc[ok] / cnt[ok]
    return score


def calibrate_threshold(fitted: FittedAE, val: Split, percentile: float) -> float:
    """Threshold = given percentile of the (real, un-injected) validation scores.

    percentile=99 means: roughly 1 % of normal-looking days will be flagged.
    """
    s = score_series(fitted, val.y)
    fitted.threshold = float(np.nanpercentile(s, percentile))
    return fitted.threshold


def predict(fitted: FittedAE, split: Split):
    """Returns (score, is_anomaly) arrays aligned with split.t."""
    s = score_series(fitted, split.y)
    return s, np.nan_to_num(s, nan=-np.inf) > fitted.threshold


# =============================================================================
# 5. Hyper-parameter search (Optuna)
# =============================================================================
@dataclass
class SearchResult:
    study: object
    best_params: dict        # model params + "percentile" (pop it before fit_window_autoencoder)
    best_value: float
    percentile_f1: dict


def sigma_of_daily_change(train: Split) -> float:
    d = np.diff(train.y)
    return float(np.nanstd(d))


def _proxy_scores(fitted, val_injected: Split):
    s = score_series(fitted, val_injected.y)
    ok = ~np.isnan(s)
    return s[ok], val_injected.is_anomaly[ok]


def optimize_window_autoencoder(train: Split, val: Split, n_trials: int = 30,
                                n_events: int = 40, seed: int = 0, device=None):
    """Optuna search. Objective = average precision on val with injected anomalies.

    Average precision does not need a threshold, so the search only tunes the
    model; the percentile is then chosen separately (best F1 on the same proxy)
    and returned inside result.best_params["percentile"].
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    sig = sigma_of_daily_change(train)
    val_inj = inject_anomalies(val, sig, n_events=n_events, seed=seed + 1)

    def objective(trial: optuna.Trial) -> float:
        params = dict(
            w=trial.suggest_categorical("w", [14, 21, 30, 45, 60, 90]),
            hidden=trial.suggest_categorical("hidden", [32, 64, 128, 256]),
            latent=trial.suggest_int("latent", 2, 16),
            dropout=trial.suggest_float("dropout", 0.0, 0.3),
            lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True),
            noise_std=trial.suggest_float("noise_std", 0.0, 0.3),
            trim_frac=trial.suggest_categorical("trim_frac", [0.0, 0.01, 0.03]),
        )
        fitted = fit_window_autoencoder(train, val, seed=seed, device=device, **params)
        s, y_true = _proxy_scores(fitted, val_inj)
        if y_true.sum() == 0:
            return 0.0
        trial.set_user_attr("val_loss", fitted.history[1][-1])
        return float(average_precision_score(y_true, s))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    # pick the percentile with the best F1 on the proxy, using the best model
    best = dict(study.best_params)
    fitted = fit_window_autoencoder(train, val, seed=seed, device=device, **best)
    s_clean = score_series(fitted, val.y)
    s_inj, y_true = _proxy_scores(fitted, val_inj)
    grid = [90, 95, 97, 98, 99, 99.5]
    f1s = [f1_score(y_true, s_inj > np.nanpercentile(s_clean, p)) for p in grid]
    best["percentile"] = grid[int(np.argmax(f1s))]
    return SearchResult(study=study, best_params=best, best_value=study.best_value,
                        percentile_f1=dict(zip(grid, f1s)))


def print_leaderboard(search: SearchResult, title: str = "Window autoencoder", top: int = 5):
    df = search.study.trials_dataframe()
    cols = ["number", "value"] + [c for c in df.columns if c.startswith("params_")]
    print(f"== {title} (top {top} by average precision on injected anomalies) ==")
    print(df.sort_values("value", ascending=False)[cols].head(top).to_string(index=False))
    print("F1 per percentile (best model):", {k: round(v, 3) for k, v in search.percentile_f1.items()})


# =============================================================================
# 6. Evaluation on synthetic anomalies + glue towards ALTx
# =============================================================================
def evaluate_on_injected(fitted: FittedAE, split: Split, sigma_diff: float,
                         n_events: int = 40, seed: int = 123) -> dict:
    """Sanity check on a split with fresh synthetic anomalies (e.g. test)."""
    inj = inject_anomalies(split, sigma_diff, n_events=n_events, seed=seed)
    s = score_series(fitted, inj.y)
    ok = ~np.isnan(s)
    pred = s[ok] > fitted.threshold
    return dict(
        average_precision=float(average_precision_score(inj.is_anomaly[ok], s[ok])),
        f1=float(f1_score(inj.is_anomaly[ok], pred)),
        flagged_frac=float(pred.mean()),
    )


def anomaly_indices(fitted: FittedAE, split: Split) -> list[int]:
    """Integer positions of flagged days (this is `anomaly_train` for the ALTx cutting step)."""
    _, flag = predict(fitted, split)
    return np.flatnonzero(flag).tolist()


def robust_rank(score: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Map scores to [0, 1] by their rank inside `reference` (e.g. val scores).

    AE errors and ALTx scores live on different scales; ranking against the
    validation distribution makes them comparable before combining.
    """
    ref = np.sort(reference[~np.isnan(reference)])
    out = np.searchsorted(ref, score, side="right") / max(len(ref), 1)
    out[np.isnan(score)] = np.nan
    return out


def robust_log_z(score: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Standardise squared-error-like scores: log, then (x - median) / MAD of the reference.

    Unlike a rank transform this does not saturate at 1.0 for scores beyond the
    validation range, so very large anomalies stay ordered by their size.
    """
    eps = 1e-12
    ref = np.log(reference[~np.isnan(reference)] + eps)
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826 + eps
    return (np.log(score + eps) - med) / mad


def combine_scores(ae_score, altx_score, ae_ref, altx_ref, how="max") -> np.ndarray:
    """Combine two per-day scores (same length, same dates) after putting both on a log-z scale
    defined by their validation distributions. how: "max" or "mean"."""
    a = robust_log_z(ae_score, ae_ref)
    b = robust_log_z(altx_score, altx_ref)
    return np.fmax(a, b) if how == "max" else np.nanmean(np.vstack([a, b]), axis=0)
