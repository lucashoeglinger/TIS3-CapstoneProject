"""Evaluation and plotting library for the Kienstock forecasts (issue #5 "Evaluations").

Every plot function returns a matplotlib Figure and accepts ``ax=`` to draw into an
existing axes. Call ``viz.set_style()`` once in a notebook for the project look.

All models hand in their forecasts in the same long table (one row per model and day):

    date         the forecast day (e.g. 2027-01-01 .. 2027-01-31)
    issue_date   last day of data the forecast was allowed to use (30 Dec)
    model        e.g. "XGBoost", "Persistence"
    model_class  baseline, statistical, classical_ml, neural or meta_learner
    y_pred       predicted level in cm
    target_year  optional, the January the forecast belongs to (default: year of `date`)

Rules for a fair comparison (lecture 4):

* the lead time is counted from ``issue_date`` (1 Jan from a 30 Dec issue = 2 days)
* the climatology and persistence baselines only use data observed by the issue date
* only really observed days are scored (interpolated / provisional days are skipped)
* every model is scored on the same cases: the same (issue_date, date) pairs

Typical use::

    from utils import viz
    data = viz.load_processed()
    issues = viz.issue_dates(range(2017, 2027))            # 30 Dec of the year before
    preds = pd.concat([my_predictions, viz.baseline_predictions(data["clean"], issues)])
    preds = viz.add_truth(preds, data["clean"])
    scores = viz.score_models(preds)
    viz.plot_leaderboard(scores)
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import process_kienstock as prep
from utils import scoring

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

TARGET_YEAR = 2027                # the January we forecast
ISSUE_MONTH_DAY = (12, 30)        # forecast origin: 30 Dec (submission on 31 Dec)

_doy365 = prep._doy365

# ----------------------------------------------------------------------------
# Style: one colour per model class, so a class keeps its colour in every chart
# ----------------------------------------------------------------------------
MODEL_CLASSES = ["baseline", "statistical", "classical_ml", "neural", "meta_learner"]
CLASS_COLORS = {"baseline": "#8c8c8c", "statistical": "#257de0", "classical_ml": "#f47230",
                "neural": "#00b894", "meta_learner": "#6a4ce2"}
LINESTYLES = ["-", "--", "-.", ":"]       # 1st, 2nd, 3rd ... model of the same class
HATCHES = {"-": "", "--": "//", "-.": "..", ":": "xx"}   # the same for bar charts
OBSERVED_COLOR = "#191919"

METRIC_LABELS = {
    "mae_cm": "MAE (cm), lower is better",
    "rmse_cm": "RMSE (cm), lower is better",
    "bias_cm": "Bias (cm), closest to 0 is best",
    "ss_pers_mae": "Skill vs persistence (MAE), higher is better",
    "ss_clim_mae": "Skill vs climatology (MAE), higher is better",
}
LOWER_IS_BETTER = {"mae_cm", "rmse_cm", "wmape_pct", "mape_pct", "smape_pct"}
HIGHER_IS_BETTER = {"nse", "log_nse", "kge", "ss_clim_rmse", "ss_clim_mae", "ss_pers_rmse", "ss_pers_mae"}

STYLE = {
    "figure.figsize": (11, 4.5),
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#e6e6e6",
    "legend.frameon": False,
}


def set_style() -> None:
    """Apply the project plot style (call once at the top of a notebook)."""
    plt.rcParams.update(STYLE)


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = 200) -> Path:
    """Save a figure (png/pdf by suffix), creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def _fig_ax(ax, figsize=None):
    if ax is not None:
        return ax.figure, ax
    return plt.subplots(figsize=figsize or STYLE["figure.figsize"])


def _model_styles(preds: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(model, colour, line style) for every model, sorted by class then name."""
    m = preds[["model", "model_class"]].drop_duplicates()
    m = m.assign(order=m["model_class"].map(MODEL_CLASSES.index)).sort_values(["order", "model"])
    out = []
    for cls, g in m.groupby("model_class", sort=False):
        for k, model in enumerate(g["model"]):
            out.append((model, CLASS_COLORS[cls], LINESTYLES[k % len(LINESTYLES)]))
    return out


# ----------------------------------------------------------------------------
# Data and the two simplest baselines
# ----------------------------------------------------------------------------
def load_processed(folder: str | Path = PROCESSED) -> dict[str, pd.DataFrame]:
    """Read every kienstock_*.parquet in the processed folder, e.g. {"clean": ..., "climatology": ...}."""
    out = {f.stem.removeprefix("kienstock_"): pd.read_parquet(f)
           for f in sorted(Path(folder).glob("kienstock_*.parquet"))}
    if not out:
        raise FileNotFoundError(f"no kienstock_*.parquet in {folder} - run process_kienstock.py first")
    return out


def observed_level(clean: pd.DataFrame) -> pd.Series:
    """Level on days with a real, final measurement (interpolated and provisional days -> NaN)."""
    level = clean["level_cm"].astype("float64")
    for flag in ("level_imputed", "provisional"):
        if flag in clean:
            level = level.mask(clean[flag].astype(bool))
    return level


def last_observed(clean: pd.DataFrame, issue) -> float:
    """The last really observed level on or before `issue`."""
    hist = observed_level(clean).loc[:pd.Timestamp(issue)].dropna()
    if hist.empty:
        raise ValueError(f"no observed level available by {pd.Timestamp(issue).date()}")
    return float(hist.iloc[-1])


def issue_dates(years, month_day: tuple[int, int] = ISSUE_MONTH_DAY) -> dict[int, pd.Timestamp]:
    """{target_year: issue_date} with the issue date on `month_day` of the year before
    (default 30 Dec), so backtests use the same lead times as the real 2027 forecast."""
    return {int(y): pd.Timestamp(int(y) - 1, *month_day) for y in years}


def fold_climatology(clean: pd.DataFrame, issue) -> pd.DataFrame:
    """Climatology fitted only on observations up to `issue` (and at most the pipeline's
    reference period), so a backtest fold never sees its own target."""
    issue = pd.Timestamp(issue).normalize()
    history = observed_level(clean).loc[:issue].dropna()
    end = min(issue, pd.Timestamp(prep.CLIM_END))
    return prep.fit_climatology(history, prep.CLIM_START, str(end.date()))


def clim_for_dates(clim: pd.DataFrame, dates) -> pd.Series:
    """Climatological mean level for any dates (same lookup as the pipeline, incl. 29 Feb)."""
    idx = pd.DatetimeIndex(dates)
    return pd.Series(prep.clim_lookup(clim["clim_mean"], idx), index=idx, name="clim_cm")


def baseline_predictions(clean: pd.DataFrame, issues: dict[int, pd.Timestamp]) -> pd.DataFrame:
    """Climatology and persistence for every January in `issues` ({target_year: issue_date}).

    * Climatology   day-of-year mean, fitted only on data observed by the issue date
    * Persistence   last really observed level by the issue date, for all 31 days
    """
    rows = []
    for year, issue in issues.items():
        dates = pd.date_range(f"{year}-01-01", f"{year}-01-31")
        base = pd.DataFrame({"date": dates, "issue_date": issue, "target_year": year})
        clim = clim_for_dates(fold_climatology(clean, issue), dates).to_numpy()
        rows.append(base.assign(model="Climatology", model_class="baseline", y_pred=clim))
        rows.append(base.assign(model="Persistence", model_class="baseline",
                                y_pred=last_observed(clean, issue)))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------
# Predictions table: check, add the truth, score
# ----------------------------------------------------------------------------
def check_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    """Check a predictions table and add target_year and horizon_days (days after issue)."""
    missing = {"date", "issue_date", "model", "model_class", "y_pred"} - set(preds.columns)
    if missing:
        raise ValueError(f"predictions table lacks columns {sorted(missing)}")
    out = preds.copy().reset_index(drop=True)
    unknown = set(out["model_class"]) - set(MODEL_CLASSES)
    if unknown:
        raise ValueError(f"unknown model_class {sorted(unknown)}; use one of {MODEL_CLASSES}")
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["issue_date"] = pd.to_datetime(out["issue_date"]).dt.normalize()
    out["y_pred"] = out["y_pred"].astype("float64")
    if "target_year" not in out:
        out["target_year"] = out["date"].dt.year
    lead = (out["date"] - out["issue_date"]).dt.days
    if (lead <= 0).any():
        raise ValueError("every forecast date must lie after its issue_date")
    if "horizon_days" in out and not out["horizon_days"].eq(lead).all():
        raise ValueError("horizon_days does not match date - issue_date")
    out["horizon_days"] = lead
    if out.duplicated(["model", "issue_date", "date"]).any():
        raise ValueError("duplicate rows for the same model, issue date and date")
    return out


def add_truth(preds: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """Add ``y_true`` (observed level, NaN on interpolated/provisional/future days) and the
    climatology (``clim_cm``) and persistence (``pers_cm``) of each issue date for skill scores."""
    out = check_predictions(preds)
    out["y_true"] = out["date"].map(observed_level(clean))
    out["clim_cm"] = np.nan
    out["pers_cm"] = np.nan
    for issue, idx in out.groupby("issue_date").groups.items():
        clim = fold_climatology(clean, issue)
        out.loc[idx, "clim_cm"] = clim_for_dates(clim, out.loc[idx, "date"]).to_numpy()
        out.loc[idx, "pers_cm"] = last_observed(clean, issue)
    return out


def common_cases(preds: pd.DataFrame) -> pd.DataFrame:
    """Keep only the cases (issue_date, date) that are observed and forecast by EVERY model,
    so all models are scored on exactly the same days. A model issued on another day than
    the others shares no case with them."""
    if "y_true" not in preds:
        raise ValueError("call add_truth(...) first")
    valid = preds[preds["y_true"].notna() & np.isfinite(preds["y_pred"])]
    models = preds["model"].unique()
    dead = [m for m in models if m not in set(valid["model"])]
    if dead:
        raise ValueError(f"no usable (observed and finite) forecast days for {dead}")
    n_models = valid.groupby(["issue_date", "date"])["model"].transform("nunique")
    out = valid[n_models == len(models)]
    if out.empty:
        raise ValueError("no case (issue date, day) has an observation and a forecast from "
                         "every model - did all models use the same issue date?")
    n_all = len(preds[["issue_date", "date"]].drop_duplicates())
    n_kept = len(out[["issue_date", "date"]].drop_duplicates())
    if n_kept < n_all:
        warnings.warn(f"{n_all - n_kept} forecast case(s) left out: not observed yet, or missing "
                      "from at least one model (or issued on another day)", stacklevel=2)
    return out


def score_models(preds: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """One row per model (and per `by`, e.g. "target_year") with the metrics of
    ``scoring.evaluate_forecast`` on the common cases, plus ``n`` (days scored)."""
    cases = common_cases(preds).reset_index(drop=True)
    keys = ["model"] + ([by] if by else [])
    rows = []
    for key, g in cases.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        g = g.reset_index(drop=True)
        res = scoring.evaluate_forecast(g["y_true"], g["y_pred"], y_clim=g["clim_cm"], y_pers=g["pers_cm"])
        rows.append({**dict(zip(keys, key)), "model_class": g["model_class"].iloc[0], **res.to_dict()})
    return pd.DataFrame(rows)


def best_first(scores: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Sort scores from best to worst for `metric`."""
    s = scores.dropna(subset=[metric])
    if metric == "bias_cm":
        return s.sort_values(metric, key=abs)
    if metric not in LOWER_IS_BETTER | HIGHER_IS_BETTER:
        raise ValueError(f"no ranking rule for {metric!r}")
    return s.sort_values(metric, ascending=metric in LOWER_IS_BETTER)


# ----------------------------------------------------------------------------
# Data plots
# ----------------------------------------------------------------------------
def plot_series(clean: pd.DataFrame, start: str | None = None, end: str | None = None,
                rolling: int | None = 365, ax=None, title: str = "Danube water level at Kienstock") -> plt.Figure:
    """Daily level over time with a rolling mean (rolling=None for no mean)."""
    fig, ax = _fig_ax(ax)
    d = clean["level_cm"].loc[start:end]
    ax.plot(d.index, d, linewidth=0.8, label="Daily level")
    if rolling:
        r = clean["level_cm"].rolling(rolling, min_periods=rolling // 2, center=True).mean().loc[start:end]
        ax.plot(r.index, r, color=OBSERVED_COLOR, linewidth=2, label=f"{rolling}-day mean")
    ax.set_ylabel("Water level (cm)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    return fig


def plot_climatology(clim: pd.DataFrame, clean: pd.DataFrame | None = None, years=(),
                     ax=None, title: str = "Seasonal cycle (climatology)") -> plt.Figure:
    """Mean level by day of year with a +-1 standard deviation band; overlay single winters.
    The x axis runs July -> June, so January sits in the middle."""
    fig, ax = _fig_ax(ax)
    order = np.r_[np.arange(182, 366), np.arange(1, 182)]       # 1 Jul .. 30 Jun
    pos = {d: k for k, d in enumerate(order)}
    m = clim["clim_mean"].reindex(order).to_numpy()
    s = clim["clim_std"].reindex(order).to_numpy()
    x = np.arange(len(order))
    ax.fill_between(x, m - s, m + s, alpha=0.25, linewidth=0, label="Mean ± 1 SD")
    ax.plot(x, m, label="Mean")
    for y in years:
        seg = clean["level_cm"].loc[f"{y - 1}-07-01":f"{y}-06-30"].dropna()
        ax.plot([pos[d] for d in _doy365(seg.index)], seg.to_numpy(), linewidth=1.2,
                label=f"Winter {y - 1}/{str(y)[-2:]}")
    jan = pos[1]
    ax.axvspan(jan, jan + 30, color="#f2f2f2", zorder=0)
    ax.set_xticks([pos[d] for d in [182, 213, 244, 274, 305, 335, 1, 32, 60, 91, 121, 152]])
    ax.set_xticklabels(["Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"])
    ax.set_ylabel("Water level (cm)")
    ax.set_title(title)
    ax.legend(loc="upper left", ncols=3, fontsize=9)
    return fig


def january_summary(clean: pd.DataFrame, max_missing: int = 0) -> pd.DataFrame:
    """One row per year with the mean, min and max of the really observed January level.
    A January with more than `max_missing` unobserved days (or not over yet) gets NaN."""
    level = observed_level(clean)
    jan = level[level.index.month == 1]
    g = jan.groupby(jan.index.year)
    out = g.agg(["mean", "min", "max"]).add_prefix("jan_")
    out["jan_n_observed"] = g.count()
    out.loc[31 - out["jan_n_observed"] > max_missing, ["jan_mean", "jan_min", "jan_max"]] = np.nan
    out.index.name = "year"
    return out


def plot_january_history(clean: pd.DataFrame, ax=None,
                         title: str = "January water level, year by year") -> plt.Figure:
    """Mean January level per year with its min-max range (the thing we forecast).
    `clean` is the cleaned daily data; a table from ``january_summary`` works too."""
    fig, ax = _fig_ax(ax)
    j = clean if "jan_mean" in clean else january_summary(clean)
    j = j.dropna(subset=["jan_mean"])
    ax.vlines(j.index, j["jan_min"], j["jan_max"], linewidth=6, alpha=0.3, label="January min to max")
    ax.plot(j.index, j["jan_mean"], "o-", markersize=4, label="January mean")
    ax.axhline(j["jan_mean"].mean(), color="grey", linestyle="--", linewidth=1,
               label=f"Average of all Januaries ({j['jan_mean'].mean():.0f} cm)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Water level (cm)")
    ax.set_title(title)
    ax.legend(loc="upper left", ncols=3)
    return fig


# ----------------------------------------------------------------------------
# Evaluation plots
# ----------------------------------------------------------------------------
def plot_leaderboard(scores: pd.DataFrame, metric: str = "mae_cm", ax=None,
                     title: str = "Model leaderboard") -> plt.Figure:
    """Horizontal bars, best model on top, coloured by model class."""
    s = best_first(scores, metric)
    fig, ax = _fig_ax(ax, (9, 0.45 * len(s) + 1.5))
    y = np.arange(len(s))[::-1]
    ax.barh(y, s[metric], color=[CLASS_COLORS[c] for c in s["model_class"]])
    for yi, v in zip(y, s[metric]):
        ax.text(v, yi, f" {v:.1f}", va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(s["model"])
    ax.set_xlabel(METRIC_LABELS.get(metric, metric))
    ax.set_title(f"{title} (same {int(s['n'].min())} forecast cases for every model)" if "n" in s else title)
    return fig


def plot_class_improvement(scores: pd.DataFrame, metric: str = "mae_cm",
                           select_by: pd.DataFrame | None = None, ax=None,
                           title: str = "Forecast error by model class") -> plt.Figure:
    """The best model of each class, in pipeline order (baseline -> statistical -> classical ML
    -> neural -> meta-learner), with its change against the best baseline.

    Pass `select_by` = VALIDATION scores to pick each class's model there and show its score
    on `scores` (the test). Without it the best model is picked on the data it is shown on."""
    pick = best_first(select_by if select_by is not None else scores, metric)
    reps = pick.groupby("model_class", sort=False).head(1)["model"]
    best = scores[scores["model"].isin(reps)]
    best = best.assign(order=best["model_class"].map(MODEL_CLASSES.index)).sort_values("order")
    fig, ax = _fig_ax(ax, (10, 4.8))
    x = np.arange(len(best))
    ax.bar(x, best[metric], color=[CLASS_COLORS[c] for c in best["model_class"]], width=0.6)
    base = best.loc[best["model_class"] == "baseline", metric]
    for xi, cls, v in zip(x, best["model_class"], best[metric]):
        txt = f"{v:.1f}"
        if len(base) and cls != "baseline" and metric in LOWER_IS_BETTER:
            change = (base.iloc[0] - v) / base.iloc[0] * 100
            txt += f"\n{abs(change):.0f}% {'lower' if change >= 0 else 'higher'} than baseline"
        ax.text(xi, v, txt, ha="center", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n{m}" for c, m in zip(best["model_class"], best["model"])])
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.margins(y=0.2)
    ax.set_title(title)
    return fig


def plot_forecast_vs_actual(preds: pd.DataFrame, clean: pd.DataFrame, target_year: int | None = None,
                            models=None, history_days: int = 45, ax=None,
                            title: str = "Forecast vs actual", issue_date=None) -> plt.Figure:
    """Each model's forecast curve over the observed level (and the weeks before), for ONE
    forecast: pass `issue_date` when a year has several (e.g. the winter backtest)."""
    p = check_predictions(preds)
    if issue_date is not None:
        p = p[p["issue_date"] == pd.Timestamp(issue_date).normalize()]
    elif target_year is None and p["target_year"].nunique() > 1:
        raise ValueError(f"predictions cover several years {sorted(p['target_year'].unique())}; pick target_year")
    if target_year is not None:
        p = p[p["target_year"] == target_year]
    if models is not None:
        p = p[p["model"].isin(list(models))]
    if p.empty or p["issue_date"].nunique() != 1:
        raise ValueError("choose one forecast issue date (issue_date=...)")
    issue = p["issue_date"].iloc[0]
    fig, ax = _fig_ax(ax)
    start, end = p["date"].min(), p["date"].max()
    obs = observed_level(clean).loc[start - pd.Timedelta(days=history_days):end]
    ax.plot(obs.index, obs, color=OBSERVED_COLOR, linewidth=2.5, label="Observed")
    ax.axvline(issue, color="grey", linestyle=":", linewidth=1)
    for model, color, ls in _model_styles(p):
        g = p[p["model"] == model].sort_values("date")
        ax.plot(g["date"], g["y_pred"], color=color, linestyle=ls, label=model)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_ylabel("Water level (cm)")
    ax.set_title(f"{title}, issued {issue:%d %b %Y} (dotted line)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    return fig


def plot_error_by_horizon(preds: pd.DataFrame, metric: str = "mae", models=None, ax=None,
                          title: str = "Error by forecast horizon") -> plt.Figure:
    """MAE or RMSE per lead day (days after the issue date), over all forecasts."""
    if metric not in ("mae", "rmse"):
        raise ValueError("metric must be 'mae' or 'rmse'")
    p = common_cases(preds)
    if models is not None:
        p = p[p["model"].isin(list(models))]
    err = p["y_pred"] - p["y_true"]
    p = p.assign(e=err.abs() if metric == "mae" else err ** 2)
    fig, ax = _fig_ax(ax)
    for model, color, ls in _model_styles(p):
        curve = p[p["model"] == model].groupby("horizon_days")["e"].mean()
        ax.plot(curve.index, np.sqrt(curve) if metric == "rmse" else curve, color=color, linestyle=ls, label=model)
    ax.set_xlabel("Days after the issue date")
    ax.set_ylabel(f"{metric.upper()} (cm)")
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    return fig


def plot_error_by_regime(preds: pd.DataFrame, metric: str = "mae_cm", models=None, ax=None,
                         title: str = "Error at low, normal and high water") -> plt.Figure:
    """Grouped bars for low (<= 10 % quantile), normal and high (>= 90 %) water. The
    quantiles are computed once on the observed days, so "low" means the same days for all."""
    fn = {"mae_cm": scoring.mae, "rmse_cm": scoring.rmse, "bias_cm": scoring.bias}[metric]
    p = common_cases(preds)
    if models is not None:
        p = p[p["model"].isin(list(models))]
    q_lo, q_hi = p.drop_duplicates("date")["y_true"].quantile([0.1, 0.9])   # one value per day
    regimes = {f"Low (<= {q_lo:.0f} cm)": p["y_true"] <= q_lo,
               "Normal": (p["y_true"] > q_lo) & (p["y_true"] < q_hi),
               f"High (>= {q_hi:.0f} cm)": p["y_true"] >= q_hi}
    styles = _model_styles(p)
    fig, ax = _fig_ax(ax)
    width = 0.8 / len(styles)
    for i, (model, color, ls) in enumerate(styles):
        g = p["model"] == model
        vals = [fn(p.loc[g & m, "y_true"], p.loc[g & m, "y_pred"]) for m in regimes.values()]
        ax.bar(np.arange(3) - 0.4 + width * (i + 0.5), vals, width=width, color=color,
               edgecolor="white", hatch=HATCHES[ls], label=model)
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(list(regimes))
    ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    return fig


def plot_backtest_heatmap(preds: pd.DataFrame, metric: str = "mae_cm", ax=None,
                          title: str = "Backtest: error per model and January") -> plt.Figure:
    """Model x target-year grid of one metric (darker = worse), all models on the same days."""
    best_first(pd.DataFrame({metric: []}), metric)          # unknown metric -> error
    s = score_models(preds, by="target_year")
    grid = s.pivot_table(index="model", columns="target_year", values=metric)
    grid = grid.loc[[m for m, _, _ in _model_styles(s) if m in grid.index]]
    fig, ax = _fig_ax(ax, (max(6, 0.7 * grid.shape[1] + 3), 0.5 * len(grid) + 1.8))
    if metric == "bias_cm":      # colour by the size of the bias, keep the sign in the text
        im = ax.imshow(grid.abs().to_numpy(), aspect="auto", cmap="Blues")
    else:
        im = ax.imshow(grid.to_numpy(), aspect="auto", cmap="Blues" if metric in LOWER_IS_BETTER else "Blues_r")
    ax.grid(False)
    ax.set_xticks(range(grid.shape[1]), grid.columns)
    ax.set_yticks(range(len(grid)), grid.index)
    fmt = ".0f" if metric.endswith("_cm") else ".2f"
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = abs(grid.iat[i, j]) if metric == "bias_cm" else grid.iat[i, j]
            dark = im.norm(v) > 0.6 if metric in LOWER_IS_BETTER | {"bias_cm"} else im.norm(v) < 0.4
            ax.text(j, i, format(grid.iat[i, j], fmt), ha="center", va="center", fontsize=8,
                    color="white" if dark else "black")
    fig.colorbar(im, ax=ax, label=METRIC_LABELS.get(metric, metric))
    ax.set_title(title)
    return fig


def evaluation_report(preds: pd.DataFrame, clean: pd.DataFrame, out_dir: str | Path,
                      metric: str = "mae_cm", select_by: pd.DataFrame | None = None) -> pd.DataFrame:
    """Write the main evaluation plots and scores.csv to `out_dir`; returns the scores.
    Pass `select_by` = validation scores for the class comparison (see plot_class_improvement).
    The forecast-vs-actual plot shows the latest forecast (latest issue date)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = score_models(preds)
    scores.to_csv(out_dir / "scores.csv", index=False)
    figs = {
        "leaderboard": plot_leaderboard(scores, metric),
        "class_improvement": plot_class_improvement(scores, metric, select_by=select_by),
        "error_by_horizon": plot_error_by_horizon(preds, "rmse" if metric == "rmse_cm" else "mae"),
        "error_by_regime": plot_error_by_regime(preds, metric if metric in ("mae_cm", "rmse_cm") else "mae_cm"),
        "forecast_vs_actual": plot_forecast_vs_actual(preds, clean, issue_date=preds["issue_date"].max()),
    }
    if preds["target_year"].nunique() > 1:
        figs["backtest_heatmap"] = plot_backtest_heatmap(preds, metric)
    for name, fig in figs.items():
        save_figure(fig, out_dir / f"{name}.png")
        plt.close(fig)
    return scores
