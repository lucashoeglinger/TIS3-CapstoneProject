"""Visualization library for the Kienstock forecasting project (issue #5 "Evaluations").

Every plot function returns a matplotlib Figure and accepts ``ax=`` to draw into an
existing axes. The project style is applied per plot, so importing this module does
not change anyone else's matplotlib settings.

Two groups of plots:

* Data plots (EDA)   work on the outputs of ``process_kienstock.py``
                     (``data/processed/kienstock_*.parquet``).
* Evaluation plots   work on a *predictions table* that every model writes in the
                     same format, so all model classes are compared on identical cases.

Predictions table (long format, one row per model and forecast day)::

    date         Timestamp   the forecast day (e.g. 2027-01-01 .. 2027-01-31)
    issue_date   Timestamp   last day of data the forecast was allowed to use
    model        str         e.g. "SARIMAX", "XGBoost", "LSTM", "Stacking"
    model_class  str         one of CLASS_COLORS (baseline, statistical, classical_ml,
                             neural, meta_learner)
    y_pred       float       predicted level_cm
    target_year  int         optional, derived from `date` if missing (a winter backtest
                             with several origins sets it to the January it belongs to)
    horizon_days int         optional, derived as date - issue_date if missing

Backtest rules (enforced by ``add_truth`` / ``score_models``):

* lead time is always counted from ``issue_date`` (1 Jan from a 30 Dec issue = 2 days)
* the climatology and persistence references are rebuilt per issue date from data
  that was observed by then, so no fold sees its own January
* only really observed days are scored (interpolated / provisional days are skipped)
* every model is scored on the same cases: the same (issue_date, date) pairs, so a
  model that used a different origin cannot be compared by accident

Typical use::

    from utils import viz
    data = viz.load_processed()
    issues = viz.issue_dates(range(2017, 2027))       # 30 Dec of the year before
    preds = pd.concat([my_predictions, viz.baseline_predictions(data["clean"], issues)])
    preds = viz.add_truth(preds, data["clean"])
    scores = viz.score_models(preds)
    viz.plot_leaderboard(scores)
"""
from __future__ import annotations

import functools
import warnings
from pathlib import Path
from typing import Iterable, Mapping

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

try:  # works from the repo root (tests, scripts) and from inside utils/
    from utils import process_kienstock as prep
    from utils import scoring
except ImportError:  # pragma: no cover
    import process_kienstock as prep  # type: ignore
    import scoring  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

TARGET_YEAR = 2027                # the January we forecast
ISSUE_MONTH_DAY = (12, 30)        # forecast origin: 30 Dec (submission on 31 Dec)

_doy365 = prep._doy365

# ----------------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------------
# Categorical slots in a fixed, colour-blind checked order. Colour follows the
# model CLASS, never its rank, so a class keeps its colour in every chart.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MODEL_CLASSES = ["statistical", "classical_ml", "neural", "meta_learner"]
CLASS_LABELS = {
    "baseline": "Baseline",
    "statistical": "Statistical",
    "classical_ml": "Classical ML",
    "neural": "Neural",
    "meta_learner": "Meta-learner",
}
CLASS_COLORS = {"baseline": "#8c8c8c", **dict(zip(MODEL_CLASSES, PALETTE))}
LINESTYLES = ["-", "--", "-.", ":"]
HATCHES = ["", "///", "...", "xx"]

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
ACTUAL_COLOR = "#191919"
BAND_COLOR = "#cce3fd"
DIVERGING = LinearSegmentedColormap.from_list(
    "low_high", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8a1c1d"]
)  # blue = below normal (dry), red = above normal (wet)

STYLE = {
    "figure.figsize": (11, 4.5),
    "figure.dpi": 110,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": GRID,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "text.color": TEXT,
    "lines.linewidth": 2,
    "legend.frameon": False,
}


def set_style() -> None:
    """Optional: apply the project style globally (e.g. for your own plots in a notebook)."""
    plt.rcParams.update(STYLE)


def _styled(fn):
    """Run a plot function inside the project style without touching global settings."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        # Restore only our own keys afterwards (plt.rc_context would also reset the
        # backend, which breaks inline figures in Jupyter).
        saved = {k: plt.rcParams[k] for k in STYLE}
        plt.rcParams.update(STYLE)
        try:
            return fn(*args, **kwargs)
        finally:
            plt.rcParams.update(saved)
    return wrapper


def class_color(model_class: str) -> str:
    return CLASS_COLORS.get(model_class, PALETTE[-1])


def _fig_ax(ax: plt.Axes | None, figsize: tuple[float, float] | None = None):
    if ax is not None:
        return ax.figure, ax
    fig, ax = plt.subplots(figsize=figsize or STYLE["figure.figsize"])
    return fig, ax


def _finish(ax: plt.Axes, title: str | None, subtitle: str | None = None) -> None:
    if title:
        ax.set_title(title, pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=TEXT_2, fontsize=9, va="bottom")


def _fmt(v: float) -> str:
    return f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = 200) -> Path:
    """Save a figure (png/pdf/svg by suffix), creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


# ----------------------------------------------------------------------------
# Data loading and reference forecasts
# ----------------------------------------------------------------------------
def load_processed(folder: str | Path = PROCESSED) -> dict[str, pd.DataFrame]:
    """Read every kienstock_*.parquet in the processed folder.

    Returns a dict with keys like "clean", "features", "climatology", "anomalies".
    """
    folder = Path(folder)
    out = {}
    for f in sorted(folder.glob("kienstock_*.parquet")):
        out[f.stem.removeprefix("kienstock_")] = pd.read_parquet(f)
    if not out:
        raise FileNotFoundError(f"no kienstock_*.parquet in {folder} - run process_kienstock.py first")
    return out


def clim_for_dates(clim: pd.DataFrame, dates: Iterable) -> pd.Series:
    """Climatological mean level for any dates (same lookup as the pipeline, incl. 29 Feb)."""
    idx = pd.DatetimeIndex(dates)
    return pd.Series(prep.clim_lookup(clim["clim_mean"], idx), index=idx, name="clim_cm")


def observed_level(clean: pd.DataFrame) -> pd.Series:
    """Level on days with a real, final measurement (interpolated and provisional days -> NaN)."""
    level = clean["level_cm"].astype("float64")
    for flag in ("level_imputed", "provisional"):
        if flag in clean:
            level = level.mask(clean[flag].astype(bool))
    return level


def issue_dates(
    years: Iterable[int], month_day: tuple[int, int] = ISSUE_MONTH_DAY
) -> dict[int, pd.Timestamp]:
    """{target_year: issue_date} with the issue date on `month_day` of the year before
    (default 30 Dec), so backtests use the same lead times as the real 2027 forecast."""
    return {int(y): pd.Timestamp(int(y) - 1, *month_day) for y in years}


def _as_issue_map(issues: Mapping[int, object] | Iterable[int]) -> dict[int, pd.Timestamp]:
    if isinstance(issues, Mapping):
        return {int(y): pd.Timestamp(d).normalize() for y, d in issues.items()}
    return issue_dates(issues)  # default: 30 Dec of the year before


def fold_climatology(clean: pd.DataFrame, issue: object) -> pd.DataFrame:
    """Climatology fitted only on observations up to `issue` (and at most the
    pipeline's reference period), so a backtest fold never sees its own target."""
    issue = pd.Timestamp(issue).normalize()
    history = observed_level(clean).loc[:issue].dropna()
    end = min(issue, pd.Timestamp(prep.CLIM_END))
    return prep.fit_climatology(history, prep.CLIM_START, str(end.date()))


def _last_observed(clean: pd.DataFrame, issue: pd.Timestamp) -> float:
    hist = observed_level(clean).loc[:issue].dropna()
    if hist.empty:
        raise ValueError(f"no observed level available by {issue.date()}")
    return float(hist.iloc[-1])


def baseline_predictions(
    clean: pd.DataFrame,
    issues: Mapping[int, object] | Iterable[int],
) -> pd.DataFrame:
    """Two honest reference forecasts per target January, in the predictions format.

    `issues` is {target_year: issue_date} (see ``issue_dates``) or a list of years
    (then the issue date is 30 Dec of the year before).

    * Climatology   day-of-year mean, fitted only on data observed by the issue date
    * Persistence   last really observed level on or before the issue date, for all 31 days
    """
    rows = []
    for year, issue in _as_issue_map(issues).items():
        dates = pd.date_range(f"{year}-01-01", f"{year}-01-31", freq="D")
        clim = clim_for_dates(fold_climatology(clean, issue), dates).to_numpy()
        last = _last_observed(clean, issue)
        base = pd.DataFrame({"date": dates, "issue_date": issue, "target_year": year})
        rows.append(base.assign(model="Climatology", model_class="baseline", y_pred=clim))
        rows.append(base.assign(model="Persistence", model_class="baseline", y_pred=last))
    return pd.concat(rows, ignore_index=True)


def demo_predictions(
    clean: pd.DataFrame,
    clim: pd.DataFrame,
    issues: Mapping[int, object] | Iterable[int],
    seed: int = 42,
) -> pd.DataFrame:
    """SIMULATED predictions (future truth + noise, shrinking per class) to try the plots
    before the real models exist. They look at the answer - never report them as results."""
    rng = np.random.default_rng(seed)
    spec = [("ARIMA", "statistical", 0.75, 60), ("SARIMAX", "statistical", 0.7, 55),
            ("RandomForest", "classical_ml", 0.55, 45), ("XGBoost", "classical_ml", 0.5, 42),
            ("LSTM", "neural", 0.45, 40), ("Stacking", "meta_learner", 0.4, 35)]
    rows = []
    level = clean["level_cm"]
    for year, issue in _as_issue_map(issues).items():
        dates = pd.date_range(f"{year}-01-01", f"{year}-01-31", freq="D")
        truth = level.reindex(dates).interpolate().bfill().ffill().to_numpy()
        c = clim_for_dates(clim, dates).to_numpy()
        for name, cls, w_clim, noise in spec:
            walk = np.cumsum(rng.normal(0, noise / 6, len(dates)))
            pred = w_clim * c + (1 - w_clim) * truth + walk
            rows.append(pd.DataFrame({"date": dates, "issue_date": issue, "target_year": year,
                                      "model": name, "model_class": cls, "y_pred": pred}))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------
# Predictions table: validation, truth, scoring
# ----------------------------------------------------------------------------
REQUIRED = {"date", "model", "model_class", "y_pred"}


def check_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise a predictions table (see module docstring)."""
    missing = REQUIRED - set(preds.columns)
    if missing:
        raise ValueError(f"predictions table lacks columns {sorted(missing)}")
    out = preds.copy().reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    if out[["date", "model", "model_class"]].isna().any().any():
        raise ValueError("date, model and model_class must not be empty")
    unknown = set(out["model_class"]) - set(CLASS_COLORS)
    if unknown:
        raise ValueError(f"unknown model_class {sorted(unknown)}; use one of {list(CLASS_COLORS)}")
    if out.groupby("model")["model_class"].nunique().gt(1).any():
        raise ValueError("a model is listed under more than one model_class")
    out["y_pred"] = pd.to_numeric(out["y_pred"], errors="raise").astype("float64")

    if "target_year" in out:
        if out["target_year"].isna().any():
            raise ValueError("target_year must not be empty")
        out["target_year"] = out["target_year"].astype(int)
    else:
        out["target_year"] = out["date"].dt.year

    if "issue_date" in out:
        out["issue_date"] = pd.to_datetime(out["issue_date"]).dt.normalize()
        lead = (out["date"] - out["issue_date"]).dt.days
        if lead.isna().any() or (lead <= 0).any():
            raise ValueError("every forecast date must lie after its issue_date")
        if "horizon_days" in out and not out["horizon_days"].eq(lead).all():
            raise ValueError("horizon_days does not match date - issue_date")
        out["horizon_days"] = lead
    elif "horizon_days" not in out:
        warnings.warn("no issue_date column: horizon_days counted from each model's first "
                      "forecast day, which is NOT comparable across models", stacklevel=2)
        first = out.groupby(["model", "target_year"])["date"].transform("min")
        out["horizon_days"] = (out["date"] - first).dt.days + 1

    if out.duplicated(["model", *_case_keys(out)]).any():
        raise ValueError("duplicate rows for the same model, issue date and date")
    return out


def add_truth(preds: pd.DataFrame, clean: pd.DataFrame, clim: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add ``y_true`` (observed level, NaN on interpolated/provisional/future days) and the
    two references used for skill scores:

    * ``clim_cm``  climatology fitted per issue date (only data known by then);
                   without an issue_date column the given `clim` table is used
    * ``pers_cm``  last observed level by the issue date (only with issue_date)
    """
    out = check_predictions(preds)
    out["y_true"] = out["date"].map(observed_level(clean))
    if "issue_date" in out:
        clim_cm = pd.Series(np.nan, index=out.index)
        pers_cm = pd.Series(np.nan, index=out.index)
        for issue, idx in out.groupby("issue_date").groups.items():
            dates = out.loc[idx, "date"]
            clim_cm[idx] = clim_for_dates(fold_climatology(clean, issue), dates).to_numpy()
            pers_cm[idx] = _last_observed(clean, issue)
        out["clim_cm"], out["pers_cm"] = clim_cm, pers_cm
    elif clim is not None:
        out["clim_cm"] = clim_for_dates(clim, out["date"]).to_numpy()
    return out


def _case_keys(preds: pd.DataFrame) -> list[str]:
    """What one forecast case is: a (issue_date, date) pair, or only the date without issue dates."""
    return ["issue_date", "date"] if "issue_date" in preds else ["date"]


def common_cases(preds: pd.DataFrame) -> pd.DataFrame:
    """Keep only cases (issue_date, date) that have an observation AND a finite forecast
    from every model, so all models are scored on exactly the same cases. A model that
    was issued on another day than the others shares no case with them."""
    if "y_true" not in preds:
        raise ValueError("call add_truth(...) first")
    ok = preds["y_true"].notna() & np.isfinite(preds["y_pred"])
    models = preds["model"].unique()
    dead = [m for m in models if not ok[preds["model"] == m].any()]
    if dead:
        raise ValueError(f"no usable (observed and finite) forecast days for {dead}")
    keys = _case_keys(preds)
    valid = preds[ok]
    per_case = valid.groupby(keys)["model"].nunique()
    shared = per_case.index[per_case == len(models)]
    out = valid[valid.set_index(keys).index.isin(shared)]
    if out.empty:
        raise ValueError("no case (issue date, day) has an observation and a forecast from "
                         "every model - did all models use the same issue date?")
    dropped = int(preds[keys].drop_duplicates().shape[0] - len(shared))
    if dropped:
        warnings.warn(f"{dropped} forecast case(s) left out: not observed yet, or missing "
                      "from at least one model (or issued on another day)", stacklevel=2)
    return out


def score_models(preds: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """One row per model (and per `by`, e.g. "target_year") with all metrics of
    ``scoring.evaluate_forecast`` on the common cases, plus ``model_class``,
    ``n_submitted`` (rows the model handed in, per the same keys) and ``n`` (cases scored)."""
    cases = common_cases(preds)
    keys = ["model"] + ([by] if isinstance(by, str) else list(by or []))
    submitted = preds.groupby(keys).size()
    rows = []
    for key, g in cases.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        g = g.reset_index(drop=True)
        res = scoring.evaluate_forecast(
            g["y_true"], g["y_pred"],
            y_clim=g["clim_cm"] if "clim_cm" in g else None,
            y_pers=g["pers_cm"] if "pers_cm" in g else None,
        )
        rows.append({**dict(zip(keys, key)), "model_class": g["model_class"].iloc[0],
                     "n_submitted": int(submitted[key if len(key) > 1 else key[0]]), **res.to_dict()})
    return pd.DataFrame(rows)


def _class_rank(cls: pd.Series) -> pd.Series:
    order = {c: i for i, c in enumerate(["baseline", *MODEL_CLASSES])}
    return cls.map(order).fillna(len(order))


def _model_order(preds: pd.DataFrame) -> pd.DataFrame:
    """model, model_class, style index (0 for the first model of a class, 1 for the second ...)"""
    m = (preds[["model", "model_class"]].drop_duplicates()
         .assign(_r=lambda d: _class_rank(d["model_class"])).sort_values(["_r", "model"]))
    m["k"] = m.groupby("model_class").cumcount()
    return m.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Data plots (EDA)
# ----------------------------------------------------------------------------
@_styled
def plot_series(
    clean: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
    rolling: int | None = 365,
    ax: plt.Axes | None = None,
    title: str | None = "Danube water level at Kienstock",
) -> plt.Figure:
    """Daily level over time, imputed days marked, optional rolling mean."""
    fig, ax = _fig_ax(ax)
    d = clean.loc[start:end]
    ax.plot(d.index, d["level_cm"], color=PALETTE[0], linewidth=0.8 if len(d) > 2000 else 1.5,
            label="Daily level")
    if rolling and len(d) > rolling:
        r = clean["level_cm"].rolling(rolling, min_periods=rolling // 2, center=True).mean().loc[start:end]
        ax.plot(r.index, r, color=ACTUAL_COLOR, linewidth=2, label=f"{rolling}-day mean")
    if "level_imputed" in d and d["level_imputed"].any():
        imp = d[d["level_imputed"].astype(bool)]
        ax.scatter(imp.index, imp["level_cm"], s=30, color=PALETTE[1], edgecolor="white",
                   linewidth=1, zorder=3, label=f"Interpolated ({len(imp)} days)")
    ax.set_ylabel("Water level (cm)")
    ax.legend(loc="upper left", ncols=3)
    _finish(ax, title, f"{d.index.min():%d %b %Y} to {d.index.max():%d %b %Y}")
    return fig


@_styled
def plot_climatology(
    clim: pd.DataFrame,
    clean: pd.DataFrame | None = None,
    years: Iterable[int] = (),
    n_std: float = 1.0,
    ax: plt.Axes | None = None,
    title: str | None = "Seasonal cycle (climatology)",
) -> plt.Figure:
    """Long-term mean by day of year with a +-n_std band; overlay single years.

    The x axis runs July -> June, so the January we forecast sits in the middle."""
    fig, ax = _fig_ax(ax)
    order = np.r_[np.arange(182, 366), np.arange(1, 182)]  # 1 Jul .. 30 Jun
    x = np.arange(len(order))
    m = clim["clim_mean"].reindex(order).to_numpy()
    s = clim["clim_std"].reindex(order).to_numpy()
    ax.fill_between(x, m - n_std * s, m + n_std * s, color=BAND_COLOR, linewidth=0,
                    label=f"Mean ± {n_std:g} SD (reference period)")
    ax.plot(x, m, color=PALETTE[0], label="Mean")
    if clean is not None:
        for i, y in enumerate(years):
            # season y-1/y: 1 Jul of y-1 .. 30 Jun of y
            seg = clean["level_cm"].loc[f"{y - 1}-07-01":f"{y}-06-30"].dropna()
            if seg.empty:
                continue
            pos = {d: k for k, d in enumerate(order)}
            xs = [pos[d] for d in _doy365(seg.index)]
            ax.plot(xs, seg.to_numpy(), color=PALETTE[(i + 1) % len(PALETTE)], linewidth=1.5,
                    label=f"Season {y - 1}/{str(y)[-2:]}")
    jan = (order == 1).argmax()
    ax.axvspan(jan, jan + 30, color="#f2f2f2", zorder=0)
    ax.text(jan + 15, 0.98, "January", transform=ax.get_xaxis_transform(), ha="center", va="top",
            color=TEXT_2)
    month_starts = [182, 213, 244, 274, 305, 335, 1, 32, 60, 91, 121, 152]
    ax.set_xticks([int(np.where(order == d)[0][0]) for d in month_starts])
    ax.set_xticklabels(["Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"])
    ax.set_xlim(0, len(order) - 1)
    ax.set_ylabel("Water level (cm)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=6, fontsize=9)
    _finish(ax, title)
    return fig


@_styled
def plot_anomaly(
    features: pd.DataFrame,
    start: str | None = None,
    window: int = 30,
    ax: plt.Axes | None = None,
    title: str | None = "Water level compared with normal",
) -> plt.Figure:
    """Rolling mean of the anomaly (level - climatology): red = above normal, blue = below."""
    fig, ax = _fig_ax(ax)
    a = features["anom_cm"].rolling(window, min_periods=window // 2).mean().loc[start:]
    ax.fill_between(a.index, 0, a, where=a >= 0, color=PALETTE[7], linewidth=0, interpolate=True,
                    label="Above normal")
    ax.fill_between(a.index, 0, a, where=a < 0, color=PALETTE[0], linewidth=0, interpolate=True,
                    label="Below normal")
    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.set_ylabel(f"Anomaly, {window}-day mean (cm)")
    ax.legend(loc="upper left", ncols=2)
    _finish(ax, title)
    return fig


@_styled
def plot_anomaly_heatmap(
    features: pd.DataFrame,
    start_year: int | None = None,
    ax: plt.Axes | None = None,
    title: str | None = "Anomaly by year and day of year",
) -> plt.Figure:
    """Year x day-of-year grid of the 7-day anomaly: shows dry and wet years at a glance."""
    fig, ax = _fig_ax(ax, (11, 6))
    a = features["anom_cm"].rolling(7, min_periods=4, center=True).mean()
    if start_year:
        a = a.loc[f"{start_year}-01-01":]
    df = pd.DataFrame({"v": a.to_numpy(), "year": a.index.year, "doy": _doy365(a.index)})
    grid = df.pivot_table(index="year", columns="doy", values="v")
    lim = np.nanpercentile(np.abs(grid.to_numpy()), 98)
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap=DIVERGING,
                   norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest",
                   extent=[0.5, 365.5, grid.index.max() + 0.5, grid.index.min() - 0.5])
    ax.grid(False)
    ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Year")
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("Anomaly (cm)", color=TEXT_2)
    cb.outline.set_visible(False)
    _finish(ax, title, "Red = above normal, blue = below normal, 7-day mean")
    return fig


def january_summary(clean: pd.DataFrame, max_missing: int = 0) -> pd.DataFrame:
    """One row per year with the mean, min and max of the really observed January level.

    Interpolated and provisional days do not count. A January with more than
    `max_missing` unobserved days (or one that is not over yet) gets NaN statistics."""
    level = observed_level(clean)
    jan = level[level.index.month == 1]
    g = jan.groupby(jan.index.year)
    out = g.agg(["mean", "min", "max"]).add_prefix("jan_")
    out["jan_n_observed"] = g.count()
    out.loc[31 - out["jan_n_observed"] > max_missing, ["jan_mean", "jan_min", "jan_max"]] = np.nan
    out.index.name = "year"
    return out


@_styled
def plot_january_history(
    clean: pd.DataFrame,
    ax: plt.Axes | None = None,
    title: str | None = "January water level, year by year",
) -> plt.Figure:
    """Mean January level per year with its min-max range (the thing we forecast).

    `clean` is the cleaned daily data (``kienstock_clean.parquet``); a table from
    ``january_summary`` works too."""
    fig, ax = _fig_ax(ax)
    j = clean if "jan_mean" in clean else january_summary(clean)
    j = j.dropna(subset=["jan_mean"])
    ax.vlines(j.index, j["jan_min"], j["jan_max"], color=BAND_COLOR, linewidth=6, label="January min to max")
    ax.plot(j.index, j["jan_mean"], "o-", color=PALETTE[0], markersize=5, linewidth=1.5,
            label="January mean")
    ax.axhline(j["jan_mean"].mean(), color=TEXT_2, linestyle="--", linewidth=1,
               label=f"Average of all Januaries ({j['jan_mean'].mean():.0f} cm)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Water level (cm)")
    ax.legend(loc="upper left", ncols=3)
    _finish(ax, title)
    return fig


# ----------------------------------------------------------------------------
# Evaluation plots
# ----------------------------------------------------------------------------
METRIC_LABELS = {
    "mae_cm": "MAE (cm), lower is better",
    "rmse_cm": "RMSE (cm), lower is better",
    "bias_cm": "Bias (cm), closest to 0 is best",
    "wmape_pct": "wMAPE (%), lower is better",
    "nse": "NSE, higher is better (1 = perfect)",
    "log_nse": "log-NSE, higher is better (1 = perfect)",
    "kge": "KGE, higher is better (1 = perfect)",
    "ss_clim_rmse": "Skill vs climatology (RMSE), higher is better",
    "ss_clim_mae": "Skill vs climatology (MAE), higher is better",
    "ss_pers_rmse": "Skill vs persistence (RMSE), higher is better",
    "ss_pers_mae": "Skill vs persistence (MAE), higher is better",
}
LOWER_IS_BETTER = {"mae_cm", "rmse_cm", "wmape_pct", "mape_pct", "smape_pct"}
HIGHER_IS_BETTER = {"nse", "log_nse", "kge", "ss_clim_rmse", "ss_clim_mae", "ss_pers_rmse", "ss_pers_mae"}
CLOSEST_TO_ZERO = {"bias_cm"}


def best_first(scores: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Sort scores best -> worst with an explicit rule per metric (unknown metrics are refused)."""
    s = scores.dropna(subset=[metric])
    if metric in CLOSEST_TO_ZERO:
        return s.sort_values(metric, key=abs, kind="stable")
    if metric not in LOWER_IS_BETTER | HIGHER_IS_BETTER:
        raise ValueError(f"no ranking rule for {metric!r}; use one of "
                         f"{sorted(LOWER_IS_BETTER | HIGHER_IS_BETTER | CLOSEST_TO_ZERO)}")
    return s.sort_values(metric, ascending=metric in LOWER_IS_BETTER, kind="stable")


def _class_legend(ax: plt.Axes, classes: Iterable[str], **kw) -> None:
    handles = [plt.Rectangle((0, 0), 1, 1, color=class_color(c)) for c in classes]
    ax.legend(handles, [CLASS_LABELS.get(c, c) for c in classes], **kw)


def _present_classes(cls: Iterable[str]) -> list[str]:
    cls = set(cls)
    return [c for c in ["baseline", *MODEL_CLASSES] if c in cls]


@_styled
def plot_leaderboard(
    scores: pd.DataFrame,
    metric: str = "rmse_cm",
    ax: plt.Axes | None = None,
    title: str | None = "Model leaderboard",
) -> plt.Figure:
    """Horizontal bars, best model on top, coloured by model class."""
    s = best_first(scores, metric)
    fig, ax = _fig_ax(ax, (9, 0.45 * len(s) + 1.5))
    y = np.arange(len(s))[::-1]  # first (best) row at the top
    ax.barh(y, s[metric], color=[class_color(c) for c in s["model_class"]], height=0.7,
            edgecolor="white", linewidth=2)
    for yi, v in zip(y, s[metric]):
        ax.text(v, yi, f" {_fmt(v)} ", va="center", ha="left" if v >= 0 else "right", color=TEXT, fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(s["model"])
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.set_xlabel(METRIC_LABELS.get(metric, metric))
    ax.margins(x=0.12)
    _class_legend(ax, _present_classes(s["model_class"]), loc="upper left", bbox_to_anchor=(1.01, 1))
    n = int(s["n"].min()) if "n" in s else None
    _finish(ax, title, f"Best on top, all models scored on the same {n} days" if n else "Best on top")
    return fig


@_styled
def plot_class_improvement(
    scores: pd.DataFrame,
    metric: str = "rmse_cm",
    select_by: pd.DataFrame | None = None,
    ax: plt.Axes | None = None,
    title: str | None = "Forecast error by model class",
) -> plt.Figure:
    """One representative model per class, in pipeline order (baseline -> statistical ->
    classical ML -> neural -> meta-learner), compared with the best baseline.

    Pass `select_by` = scores from EARLIER validation folds to choose each class's model
    there and show its score on `scores` (the test folds). Without it, the best model per
    class is picked on the same data it is shown on, which flatters classes with many models."""
    pick_from = select_by if select_by is not None else scores
    reps = best_first(pick_from, metric).groupby("model_class", sort=False).head(1)["model"]
    best = scores[scores["model"].isin(reps)].dropna(subset=[metric])
    best = best.assign(_r=_class_rank(best["model_class"])).sort_values("_r")
    fig, ax = _fig_ax(ax, (10, 4.8))
    x = np.arange(len(best))
    ax.bar(x, best[metric], color=[class_color(c) for c in best["model_class"]], width=0.6,
           edgecolor="white", linewidth=2)
    base = best.loc[best["model_class"] == "baseline", metric]
    ref = float(base.iloc[0]) if len(base) else None
    for xi, (_, r) in zip(x, best.iterrows()):
        v = r[metric]
        txt = _fmt(v)
        if ref is not None and r["model_class"] != "baseline":
            if metric in LOWER_IS_BETTER and ref > 0:
                change = (ref - v) / ref * 100
                txt += f"\n{abs(change):.0f}% {'lower' if change >= 0 else 'higher'} than baseline"
            elif metric in HIGHER_IS_BETTER:
                txt += f"\n{v - ref:+.2f} vs baseline"
        ax.text(xi, v, txt, ha="center", va="bottom" if v >= 0 else "top", color=TEXT, fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{CLASS_LABELS.get(c, c)}\n{m}" for c, m in zip(best["model_class"], best["model"])])
    ax.grid(axis="x", visible=False)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.margins(y=0.2)
    sub = ("Model per class chosen on earlier folds" if select_by is not None
           else "Best model per class (chosen on the same data)")
    _finish(ax, title, sub)
    return fig


@_styled
def plot_forecast_vs_actual(
    preds: pd.DataFrame,
    clean: pd.DataFrame | None = None,
    target_year: int | None = None,
    models: Iterable[str] | None = None,
    history_days: int = 45,
    ax: plt.Axes | None = None,
    title: str | None = "Forecast vs actual",
) -> plt.Figure:
    """Each model's forecast curve over the observed level (and the weeks before)."""
    p = preds.copy()
    p["date"] = pd.to_datetime(p["date"])
    years = p["date"].dt.year
    if target_year is None:
        if years.nunique() > 1:
            raise ValueError(f"predictions cover several years {sorted(years.unique())}; pick target_year")
        target_year = int(years.iloc[0])
    p = p[years == target_year]
    if models is not None:
        p = p[p["model"].isin(list(models))]
    if p.empty:
        raise ValueError("no predictions to plot")
    fig, ax = _fig_ax(ax)
    start, end = p["date"].min(), p["date"].max()
    if clean is not None:
        obs = observed_level(clean).loc[start - pd.Timedelta(days=history_days):end]
        ax.plot(obs.index, obs, color=ACTUAL_COLOR, linewidth=2.5, label="Observed", zorder=5)
    elif "y_true" in p:
        t = p.drop_duplicates("date").set_index("date")["y_true"].sort_index()
        ax.plot(t.index, t, color=ACTUAL_COLOR, linewidth=2.5, label="Observed", zorder=5)
    if "issue_date" in p:
        issue = pd.Timestamp(p["issue_date"].max())
        ax.axvline(issue, color=TEXT_2, linestyle=":", linewidth=1)
        ax.text(issue, 0.98, " issued", transform=ax.get_xaxis_transform(), va="top", color=TEXT_2, fontsize=9)
    for _, r in _model_order(p).iterrows():
        g = p[p["model"] == r["model"]].sort_values("date")
        ax.plot(g["date"], g["y_pred"], color=class_color(r["model_class"]),
                linestyle=LINESTYLES[r["k"] % len(LINESTYLES)], linewidth=1.8,
                label=f"{r['model']} ({CLASS_LABELS.get(r['model_class'], r['model_class'])})")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylabel("Water level (cm)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    _finish(ax, title, f"Target {start:%B %Y}; observed line skips interpolated days")
    return fig


@_styled
def plot_error_by_horizon(
    preds: pd.DataFrame,
    metric: str = "mae",
    models: Iterable[str] | None = None,
    ax: plt.Axes | None = None,
    title: str | None = "Error by forecast horizon",
) -> plt.Figure:
    """MAE or RMSE per lead day (days after the issue date), averaged over all target years."""
    if metric not in ("mae", "rmse"):
        raise ValueError("metric must be 'mae' or 'rmse'")
    p = common_cases(preds)
    if models is not None:
        p = p[p["model"].isin(list(models))]
    err = p["y_pred"] - p["y_true"]
    p = p.assign(_e=err.abs() if metric == "mae" else err ** 2)
    fig, ax = _fig_ax(ax)
    for _, r in _model_order(p).iterrows():
        curve = p[p["model"] == r["model"]].groupby("horizon_days")["_e"].mean()
        if metric == "rmse":
            curve = np.sqrt(curve)
        ax.plot(curve.index, curve.to_numpy(), color=class_color(r["model_class"]),
                linestyle=LINESTYLES[r["k"] % len(LINESTYLES)], label=r["model"])
    ax.set_xlabel("Days after the issue date")
    ax.set_ylabel(f"{metric.upper()} (cm)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    _finish(ax, title)
    return fig


_REGIME_METRICS = {"mae_cm": scoring.mae, "rmse_cm": scoring.rmse, "bias_cm": scoring.bias,
                   "wmape_pct": scoring.wmape}


@_styled
def plot_error_by_regime(
    preds: pd.DataFrame,
    metric: str = "mae_cm",
    low_q: float = 0.10,
    high_q: float = 0.90,
    models: Iterable[str] | None = None,
    ax: plt.Axes | None = None,
    title: str | None = "Error at low, normal and high water",
) -> plt.Figure:
    """Grouped bars per water regime. The P10/P90 thresholds are computed ONCE on the
    observed days, so "low water" means the same days for every model."""
    if metric not in _REGIME_METRICS:
        raise ValueError(f"metric must be one of {list(_REGIME_METRICS)}")
    p = common_cases(preds)
    if models is not None:
        p = p[p["model"].isin(list(models))]
    truth = p.drop_duplicates("date")["y_true"]
    q_lo, q_hi = truth.quantile(low_q), truth.quantile(high_q)
    regimes = {
        f"Low\n(<= P{low_q * 100:.0f}: {q_lo:.0f} cm)": p["y_true"] <= q_lo,
        f"Normal\n(P{low_q * 100:.0f} to P{high_q * 100:.0f})": (p["y_true"] > q_lo) & (p["y_true"] < q_hi),
        f"High\n(>= P{high_q * 100:.0f}: {q_hi:.0f} cm)": p["y_true"] >= q_hi,
    }
    order = _model_order(p)
    fn = _REGIME_METRICS[metric]
    fig, ax = _fig_ax(ax)
    width = 0.8 / len(order)
    x = np.arange(len(regimes))
    for i, r in order.iterrows():
        g = p["model"] == r["model"]
        vals = [fn(p.loc[g & m, "y_true"], p.loc[g & m, "y_pred"]) for m in regimes.values()]
        ax.bar(x - 0.4 + width * (i + 0.5), vals, width=width, color=class_color(r["model_class"]),
               edgecolor="white", linewidth=1.5, hatch=HATCHES[r["k"] % len(HATCHES)], label=r["model"])
    n_days = [int(m[p["model"] == order["model"].iloc[0]].sum()) for m in regimes.values()]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n{n} days" for k, n in zip(regimes, n_days)])
    ax.grid(axis="x", visible=False)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    _finish(ax, title, "Colour = model class, texture = second model of the same class")
    return fig


@_styled
def plot_residuals(
    preds: pd.DataFrame,
    models: Iterable[str] | None = None,
    ax: plt.Axes | None = None,
    title: str | None = "Forecast errors per model",
) -> plt.Figure:
    """Box plot of (predicted - observed). White line = median, dot = mean (= bias)."""
    p = common_cases(preds)
    if models is not None:
        p = p[p["model"].isin(list(models))]
    p = p.assign(res=p["y_pred"] - p["y_true"])
    order = _model_order(p)
    fig, ax = _fig_ax(ax, (10, 0.45 * len(order) + 1.8))
    data = [p.loc[p["model"] == m, "res"].to_numpy() for m in order["model"]]
    bp = ax.boxplot(data, orientation="horizontal", patch_artist=True, widths=0.6, showfliers=False,
                    showmeans=True, medianprops={"color": "white", "linewidth": 2},
                    meanprops={"marker": "o", "markerfacecolor": TEXT, "markeredgecolor": "white",
                               "markersize": 7})
    for patch, cls in zip(bp["boxes"], order["model_class"]):
        patch.set_facecolor(class_color(cls))
        patch.set_edgecolor("white")
    ax.set_yticks(np.arange(1, len(order) + 1))
    ax.set_yticklabels(order["model"])
    ax.invert_yaxis()
    ax.axvline(0, color=TEXT, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Predicted - observed (cm): right = too high, left = too low")
    _class_legend(ax, _present_classes(order["model_class"]), loc="upper left", bbox_to_anchor=(1.01, 1))
    _finish(ax, title, "Box = middle 50 %, white line = median, dot = mean (bias)")
    return fig


@_styled
def plot_backtest_heatmap(
    preds: pd.DataFrame,
    metric: str = "mae_cm",
    ax: plt.Axes | None = None,
    title: str | None = "Backtest: error per model and January",
) -> plt.Figure:
    """Model x target-year grid of one metric, all models on the same days."""
    if metric not in LOWER_IS_BETTER | HIGHER_IS_BETTER | CLOSEST_TO_ZERO:
        best_first(pd.DataFrame({metric: []}), metric)  # raises the standard error
    s = score_models(preds, by="target_year")
    grid = s.pivot_table(index="model", columns="target_year", values=metric)
    order = [m for m in _model_order(s)["model"] if m in grid.index]
    grid = grid.loc[order]
    fig, ax = _fig_ax(ax, (max(6, 0.7 * grid.shape[1] + 3), 0.5 * len(grid) + 1.8))
    vals = grid.to_numpy()
    blues = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#338ced", "#0e3d7e"])
    if metric in CLOSEST_TO_ZERO:  # colour by size of the bias, print the signed value
        im = ax.imshow(np.abs(vals), aspect="auto", cmap=blues)
        shade_vals = np.abs(vals)
    else:
        im = ax.imshow(vals, aspect="auto", cmap=blues if metric in LOWER_IS_BETTER else blues.reversed())
        shade_vals = vals
    norm = im.norm
    ax.grid(False)
    ax.set_xticks(range(grid.shape[1]))
    ax.set_xticklabels(grid.columns)
    ax.set_yticks(range(len(grid)))
    ax.set_yticklabels(grid.index)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isfinite(v):
                shade = norm(shade_vals[i, j])
                shade = 1 - shade if metric in HIGHER_IS_BETTER else shade
                ax.text(j, i, f"{v:.0f}" if abs(v) >= 10 else f"{v:.2f}", ha="center", va="center",
                        fontsize=8, color="white" if shade > 0.45 else TEXT)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label(METRIC_LABELS.get(metric, metric), color=TEXT_2)
    cb.outline.set_visible(False)
    _finish(ax, title, "Darker = worse")
    return fig


def evaluation_report(
    preds: pd.DataFrame,
    clean: pd.DataFrame,
    out_dir: str | Path,
    metric: str = "mae_cm",
    label: str | None = None,
    select_by: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Write every evaluation plot plus scores.csv to `out_dir`; returns the scores.

    `metric` is used by every chart that ranks or colours models (MAE by default, the main
    measure of the project). Pass `select_by` = validation scores so the class comparison
    picks each class's model on validation, not on the data it shows.

    `label` (e.g. "SIMULATED") is added to every title and file name and as a column
    in scores.csv, so demo output can never be mistaken for results."""
    out_dir = Path(out_dir)
    tag = f" ({label})" if label else ""
    prefix = f"{label.lower()}_" if label else ""
    scores = score_models(preds)
    if label:
        scores.insert(0, "label", label)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_dir / f"{prefix}scores.csv", index=False)
    last_year = int(preds["target_year"].max()) if "target_year" in preds else None
    figs = {
        "leaderboard": plot_leaderboard(scores, metric, title="Model leaderboard" + tag),
        "class_improvement": plot_class_improvement(scores, metric, select_by=select_by,
                                                    title="Forecast error by model class" + tag),
        "error_by_horizon": plot_error_by_horizon(preds, metric=metric.removesuffix("_cm") if metric
                                                  in ("mae_cm", "rmse_cm") else "mae",
                                                  title="Error by forecast horizon" + tag),
        "error_by_regime": plot_error_by_regime(preds, metric=metric if metric in ("mae_cm", "rmse_cm")
                                                else "mae_cm",
                                                title="Error at low, normal and high water" + tag),
        "residuals": plot_residuals(preds, title="Forecast errors per model" + tag),
        "forecast_vs_actual": plot_forecast_vs_actual(preds, clean, target_year=last_year,
                                                      title="Forecast vs actual" + tag),
    }
    if preds["date"].dt.year.nunique() > 1:
        figs["backtest_heatmap"] = plot_backtest_heatmap(preds, metric=metric,
                                                         title="Backtest: error per model and January" + tag)
    for name, fig in figs.items():
        save_figure(fig, out_dir / f"{prefix}{name}.png")
        plt.close(fig)
    return scores
