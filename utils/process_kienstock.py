#!/usr/bin/env python3
"""Kienstock processing pipeline.

raw daily Parquet (from load_kienstock.py; processing starts at 1978-01-01)
    -> 1. load      read + normalise the index; drop the 1976-1977 level-only period
    -> 2. validate  quality report (gaps, seams, ranges, jumps)
    -> 3. clean     full daily calendar, drop provisional day, fill short gaps
    -> 4. features  climatology, anomaly, lags, rolling stats, calendar
    -> 5. january   one row per year: January target + predictors known on the issue date
    -> 6. future    empty frame for the forecast period (last obs + 1 .. 2027-01-31)

Run (from the folder that holds the raw parquet (`clean/`)):
    uv run python process_kienstock.py build
    uv run python process_kienstock.py build --raw data/clean/kienstock_daily.parquet --out data/processed
    uv run python process_kienstock.py build --issue-date 2026-12-01      # pin the issue date

Re-run it whenever load_kienstock.py has refreshed the raw file: every output is
rebuilt from scratch, so there is no state to keep in sync.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
RAW_DEFAULT = Path("kienstock_daily.parquet")
OUT_DEFAULT = Path("data/processed")

DATA_START = "1978-01-01"       # flow measurements start here; discard the earlier level-only period

LEVEL_RANGE_CM = (0.0, 1500.0)   # physically plausible gauge readings at Kienstock
MAX_GAP_DAYS = 3                 # interpolate gaps up to this length, leave longer ones NaN
JUMP_FLAG_CM = 150.0             # day-to-day change that is only REPORTED (floods are real!)

CLIM_START, CLIM_END = DATA_START, "2023-12-31"   # reference period for the climatology
CLIM_SMOOTH_DAYS = 15            # circular smoothing of the day-of-year mean (odd!)
CLIM_STD_SMOOTH_DAYS = 31        # circular smoothing of the day-of-year std (odd!)
CLIM_MIN_OBS_PER_BIN = 20        # fewer observations in a day-of-year bin -> error, not a silent fill

TARGET_YEAR = 2027               # the January we want to predict
JAN_MAX_MISSING_DAYS = 0         # observed days a January may lack and still count as a target

LAGS = (1, 7, 14, 28)
WINDOWS = (7, 14, 30, 60)


# ----------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------
def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index).normalize()
    df.index.name = "date"
    df = df.sort_index()

    # The current input contains both measurements and their source labels. Require the flow
    # columns as well, so a wrong/old parquet file cannot silently produce a level-only dataset.
    required = {
        "level_cm", "level_cm_src", "flow_m3s", "flow_m3s_src", "provisional"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"raw file lacks required columns: {sorted(missing)}")
    if df.index.has_duplicates:
        raise ValueError("raw file has duplicate dates - the loader should give one row per day")

    # Level data begins in 1976, but flow data is only available from 1978-01-01.
    # Keep the two series aligned for every downstream processing step.
    data_start = pd.Timestamp(DATA_START)
    df = df.loc[df.index >= data_start].copy()
    if df.empty:
        raise ValueError(f"raw file contains no data on or after {DATA_START}")
    return df


# ----------------------------------------------------------------------------
# Validate
# ----------------------------------------------------------------------------
def _longest_run(mask: pd.Series) -> int:
    if not mask.any():
        return 0
    run_id = (mask != mask.shift()).cumsum()
    return int(mask.groupby(run_id).sum().max())


def validate(df: pd.DataFrame) -> dict:
    """Read-only checks. Returns a dict that ends up in quality_report.json."""
    lvl = df["level_cm"].astype("float64")
    full = pd.date_range(df.index.min(), df.index.max(), freq="D")
    jumps = lvl.diff().abs()
    lo, hi = LEVEL_RANGE_CM

    report: dict = {
        "first_date": str(df.index.min().date()),
        "last_date": str(df.index.max().date()),
        "rows": int(len(df)),
        "calendar_days_missing": int(len(full.difference(df.index))),
        "level_nan": int(lvl.isna().sum()),
        "level_nan_dates": [str(d.date()) for d in lvl.index[lvl.isna()]],
        "level_longest_nan_run": _longest_run(lvl.isna()),
        "level_out_of_range": int(((lvl < lo) | (lvl > hi)).sum()),
        "level_min_cm": float(lvl.min()),
        "level_max_cm": float(lvl.max()),
        f"jumps_over_{int(JUMP_FLAG_CM)}cm": int((jumps > JUMP_FLAG_CM).sum()),
        "provisional_dates": [str(d.date()) for d in df.index[df["provisional"].fillna(False)]],
    }
    report["level_sources"] = {
        str(k): {"first": str(g.index.min().date()), "last": str(g.index.max().date()), "n": int(len(g))}
        for k, g in df.groupby(df["level_cm_src"].astype("object"))
    }

    flow = df["flow_m3s"].astype("float64")
    flow_valid = flow.dropna()
    report["flow_m3s"] = {
        "non_null": int(flow.notna().sum()),
        "nan": int(flow.isna().sum()),
        "first_available_date": str(flow_valid.index.min().date()) if not flow_valid.empty else None,
        "last_available_date": str(flow_valid.index.max().date()) if not flow_valid.empty else None,
    }
    report["flow_sources"] = {
        str(k): {"first": str(g.index.min().date()), "last": str(g.index.max().date()), "n": int(len(g))}
        for k, g in df.groupby(df["flow_m3s_src"].astype("object"))
    }
    return report


# ----------------------------------------------------------------------------
# Clean
# ----------------------------------------------------------------------------
def clean(df: pd.DataFrame, max_gap: int = MAX_GAP_DAYS) -> pd.DataFrame:
    """Full daily calendar, one clean level column, explicit flags for everything that was changed.

    level_cm              cleaned level; NaN where unusable (long gap, provisional, out of range at the edges)
    level_imputed         True where level_cm was interpolated (short interior gap)
    level_masked          True where a raw value existed but was rejected as out of range
    level_provisional_cm  the raw value of a provisional (partial-day) row, for display only
    level_src             raw source; 'interpolated' where imputed; NaN wherever level_cm is NaN
    flow_m3s              original flow measurement; missing values are left missing
    flow_m3s_src          source of the original flow measurement
    """
    # Start the calendar at the common level/flow start, even if the first raw row is later
    # because of a missing observation on the first day(s).
    full = pd.date_range(DATA_START, df.index.max(), freq="D", name="date")
    df = df.reindex(full)

    lvl_raw = df["level_cm"].astype("float64")
    lo, hi = LEVEL_RANGE_CM
    masked = lvl_raw.notna() & ((lvl_raw < lo) | (lvl_raw > hi))
    lvl = lvl_raw.mask((lvl_raw < lo) | (lvl_raw > hi))            # impossible values -> NaN

    provisional = df["provisional"].astype("boolean").fillna(False).astype(bool)
    final = lvl.mask(provisional)                                  # partial-day values are not training data

    # Fill only gaps that are entirely <= max_gap days long. (interpolate(limit=) would fill the
    # first N days of a LONG gap.) limit_area="inside" never extrapolates, so leading/trailing
    # NaN runs stay NaN even though their length qualifies.
    isna = final.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    fillable = isna & (run_len <= max_gap)
    interp = final.interpolate(method="time", limit_area="inside")
    level = final.where(~fillable, interp)
    imputed = isna & level.notna()                                 # what was REALLY filled

    out = pd.DataFrame(index=full)
    out["level_cm"] = level
    out["level_imputed"] = imputed
    out["level_masked"] = masked
    out["level_provisional_cm"] = lvl.where(provisional)           # kept for display, never for training
    out["provisional"] = provisional
    if "level_cm_src" in df.columns:
        src = df["level_cm_src"].astype("object")
        out["level_src"] = src.mask(level.isna()).mask(imputed, "interpolated")
    out["flow_m3s"] = df["flow_m3s"].astype("float64")
    out["flow_m3s_src"] = df["flow_m3s_src"].astype("object")

    assert out.index.is_unique and out.index.is_monotonic_increasing
    return out


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
# Day-of-year axis with 365 bins. A leap year's days after 28 Feb are shifted by one, so 1 Mar is
# always bin 60, and 29 Feb has no bin of its own: it is left out of the climatology FIT (otherwise
# 28 Feb would get two observations in leap years and one in other years, i.e. leap years would be
# double-weighted) and gets the average of bins 59 and 60 at LOOKUP time.
def _doy365(idx: pd.DatetimeIndex) -> np.ndarray:
    """Day of year on a 365-day axis (29 Feb shares the bin of 28 Feb)."""
    doy = idx.day_of_year.to_numpy()
    return np.where(idx.is_leap_year & (doy > 59), doy - 1, doy)


def _is_feb29(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((idx.month == 2) & (idx.day == 29))


def clim_lookup(col: pd.Series, idx: pd.DatetimeIndex) -> np.ndarray:
    vals = col.reindex(_doy365(idx)).to_numpy(dtype="float64", copy=True)   # copy: pandas may hand back a read-only view
    feb29 = _is_feb29(idx)
    if feb29.any():
        vals[feb29] = 0.5 * (col.loc[59] + col.loc[60])
    return vals


def _circ_smooth(s: pd.Series, win: int) -> pd.Series:
    """Centred moving average over the year-circle. min_periods=win: if a bin were NaN the
    result is NaN too (loud), never quietly filled from the neighbours."""
    if win < 1 or win % 2 == 0:
        raise ValueError(f"smoothing window must be odd, got {win}")
    ext = pd.concat([s.iloc[-win:], s, s.iloc[:win]])
    sm = ext.rolling(win, center=True, min_periods=win).mean().iloc[win:-win]
    sm.index = s.index
    return sm


def fit_climatology(
    level: pd.Series,
    start: str,
    end: str,
    smooth: int = CLIM_SMOOTH_DAYS,
    std_smooth: int = CLIM_STD_SMOOTH_DAYS,
    min_obs: int = CLIM_MIN_OBS_PER_BIN,
) -> pd.DataFrame:
    """Smoothed day-of-year mean/std over [start, end], plus clim_n = observations per bin.
     Call again with an earlier `end` in every backtest fold, otherwise the climatology sees the future."""
    ref = level.loc[start:end].dropna()
    ref = ref[~_is_feb29(ref.index)]
    doy = pd.Series(_doy365(ref.index), index=ref.index)
    grp = ref.groupby(doy)
    
    bins = range(1, 366)
    n = grp.count().reindex(bins, fill_value=0)
    thin = n[n < min_obs]
    if len(thin):
        raise ValueError(
            f"climatology: {len(thin)} day-of-year bins have fewer than {min_obs} observations "
            f"(first: bin {int(thin.index[0])}, n={int(thin.iloc[0])}). "
            "Widen the reference period or fix the gaps - not filling them silently."
        )

    out = pd.DataFrame(
        {
            "clim_mean": _circ_smooth(grp.mean().reindex(bins), smooth),
            "clim_std": _circ_smooth(grp.std().reindex(bins), std_smooth),
            "clim_n": n,
        }
    )

    assert not out[["clim_mean", "clim_std"]].isna().any().any()
    return out


def add_features(df: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    doy = _doy365(out.index)
    out["clim_cm"] = clim_lookup(clim["clim_mean"], out.index)
    out["clim_std_cm"] = clim_lookup(clim["clim_std"], out.index)
    out["anom_cm"] = out["level_cm"] - out["clim_cm"]
    out["anom_z"] = out["anom_cm"] / out["clim_std_cm"]

    angle = 2 * np.pi * doy / 365.0
    out["doy_sin"], out["doy_cos"] = np.sin(angle), np.cos(angle)
    out["month"] = out.index.month

    lvl, anom = out["level_cm"], out["anom_cm"]
    for k in LAGS:
        out[f"lag_{k}"] = lvl.shift(k)
    for w in WINDOWS:
        mp = max(1, int(w * 0.8))
        out[f"mean_{w}"] = lvl.rolling(w, min_periods=mp).mean()
        out[f"anom_mean_{w}"] = anom.rolling(w, min_periods=mp).mean()
    out["min_30"] = lvl.rolling(30, min_periods=24).min()
    out["max_30"] = lvl.rolling(30, min_periods=24).max()
    out["change_14"] = lvl - lvl.shift(14)
    out["anom_mean_365"] = anom.rolling(365, min_periods=300).mean()   # long-term state (drought / wet year)
    return out


# ----------------------------------------------------------------------------
#  January table
# ----------------------------------------------------------------------------
PREDICTORS = [
    "level_cm", "anom_cm", "anom_z", "mean_7", "mean_30", "min_30", "max_30",
    "anom_mean_7", "anom_mean_14", "anom_mean_30", "anom_mean_60", "anom_mean_365", "change_14",
]


def _same_day(ts: pd.Timestamp, year: int) -> pd.Timestamp:
    try:
        return pd.Timestamp(year, ts.month, ts.day)
    except ValueError:                       # 29 Feb in a non-leap year
        return pd.Timestamp(year, ts.month, 28)


def january_table(
    feat: pd.DataFrame,
    target_year: int,
    issue_date: str | pd.Timestamp | None = None,
    max_missing: int = JAN_MAX_MISSING_DAYS,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """One row per year Y = first_year+1 .. target_year.

    Predictors are read on the issue date moved to year Y-1 (same month/day), so every row has
    the same horizon as the row you actually predict. The issue date is the last observation,
    capped at 31 Dec of target_year-1, unless given explicitly. The cap is what keeps the table
    stable after New Year: re-running on 10 Jan 2027 still issues from 31 Dec 2026 instead of
    silently switching to a 2028 problem.

    Targets use OBSERVED days only (never interpolated ones). target_status:
      complete    January is in the past and has at most `max_missing` unobserved days
      incomplete  January is in the past but lacks too many observed days -> targets NaN
      pending     January is not over yet (the row you predict) -> targets NaN
    """
    last_obs = feat["level_cm"].last_valid_index()
    latest_allowed = min(last_obs, pd.Timestamp(target_year - 1, 12, 31))
    issue = pd.Timestamp(issue_date) if issue_date is not None else latest_allowed
    if issue > latest_allowed:
        raise ValueError(
            f"issue date {issue.date()} is after the last allowed date {latest_allowed.date()} "
            f"(last observation / 31 Dec {target_year - 1})"
        )
    if issue not in feat.index or pd.isna(feat.at[issue, "level_cm"]):
            raise ValueError(f"no usable level on issue date {issue.date()}")

    rows = []
    for year in range(feat.index.min().year + 1, target_year + 1):
        issue_y = _same_day(issue, year - 1)
        if issue_y not in feat.index or pd.isna(feat.at[issue_y, "level_cm"]):
            continue
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 1, 31)
        n_days = (end - start).days + 1
        jan = feat.loc[start:end]
        observed = jan["level_cm"].notna() & ~jan["level_imputed"]
        n_obs, n_imp = int(observed.sum()), int(jan["level_imputed"].sum())

        if end > last_obs:
            status = "pending"
        elif n_days - n_obs <= max_missing:
            status = "complete"
        else:
            status = "incomplete"
        ok = status == "complete"
        jl, ja = jan["level_cm"].where(observed), jan["anom_cm"].where(observed)

        row = {
            "target_year": year,
            "target_status": status,
            "issue_date": issue_y,
            "horizon_days": (start - issue_y).days,          # issue date -> 1 January
            "jan_mean": jl.mean() if ok else np.nan,
            "jan_median": jl.median() if ok else np.nan,
            "jan_min": jl.min() if ok else np.nan,
            "jan_max": jl.max() if ok else np.nan,
            "jan_anom_mean": ja.mean() if ok else np.nan,
            "jan_n_observed": n_obs,
            "jan_n_imputed": n_imp,
            "issue_imputed": bool(feat.at[issue_y, "level_imputed"]),
        }
        row.update({f"x_{c}": feat.at[issue_y, c] for c in PREDICTORS})
        rows.append(row)

    table = pd.DataFrame(rows).set_index("target_year")
    assert table.index.max() == target_year, "no predictor row for the target year"
    return table, issue


# ----------------------------------------------------------------------------
# Future frame
# ----------------------------------------------------------------------------
def future_frame(feat: pd.DataFrame, clim: pd.DataFrame, target_year: int) -> pd.DataFrame:
    last = feat["level_cm"].last_valid_index()
    idx = pd.date_range(last + pd.Timedelta(days=1), pd.Timestamp(target_year, 1, 31), freq="D", name="date")
    doy = _doy365(idx)
    fut = pd.DataFrame(index=idx)
    fut["clim_cm"] = clim_lookup(clim["clim_mean"], idx)
    fut["clim_std_cm"] = clim_lookup(clim["clim_std"], idx)
    fut["doy_sin"], fut["doy_cos"] = np.sin(2 * np.pi * doy / 365.0), np.cos(2 * np.pi * doy / 365.0)
    fut["month"] = idx.month
    fut["horizon_days"] = (idx - last).days
    return fut


# ----------------------------------------------------------------------------
# Write
# ----------------------------------------------------------------------------
def write_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, compression="zstd")
    tmp.replace(path)                      # atomic: a crash never leaves half a file behind


def build(raw: Path, out_dir: Path, max_gap: int, target_year: int,
          issue_date: str | None, jan_max_missing: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw(raw)
    report = validate(df)
    clean_df = clean(df, max_gap)
    clim = fit_climatology(clean_df["level_cm"], CLIM_START, CLIM_END)
    feat = add_features(clean_df, clim)
    jan, issue = january_table(feat, target_year, issue_date, jan_max_missing)
    fut = future_frame(feat, clim, target_year)

    last_final = clean_df["level_cm"].last_valid_index()
    report["clean"] = {
        "data_start": DATA_START,
        "last_final_date": str(last_final.date()),
        "imputed_days": int(clean_df["level_imputed"].sum()),
        "masked_out_of_range_days": int(clean_df["level_masked"].sum()),
        "level_nan_after_clean": int(clean_df["level_cm"].isna().sum()),
        "max_gap_days": max_gap,
    }
    report["climatology"] = {
        "period": [CLIM_START, CLIM_END],
        "min_obs_per_bin": int(clim["clim_n"].min()),
        "max_obs_per_bin": int(clim["clim_n"].max()),
    }
    report["january_table"] = {
        "target_year": target_year,
        "issue_date": str(issue.date()),
        "rows": int(len(jan)),
        "status_counts": {str(k): int(v) for k, v in jan["target_status"].value_counts().items()},
        "horizon_days_at_forecast_row": int(jan["horizon_days"].iloc[-1]),
        "max_missing_days_allowed": jan_max_missing,
    }

    write_parquet(clean_df, out_dir / "kienstock_clean.parquet")
    write_parquet(feat, out_dir / "kienstock_features.parquet")
    write_parquet(jan, out_dir / "kienstock_january.parquet")
    write_parquet(fut, out_dir / "kienstock_future.parquet")
    write_parquet(clim , out_dir / "kienstock_climatology.parquet")
    (out_dir / "quality_report.json").write_text(json.dumps(report, indent=2, default=str))

    print(f"raw        : {report['rows']} rows, {report['first_date']} .. {report['last_date']}")
    print(f"NaN levels : {report['level_nan']} (longest run {report['level_longest_nan_run']}) "
          f"-> {report['clean']['level_nan_after_clean']} left after cleaning "
          f"({report['clean']['imputed_days']} interpolated)")
    print(f"provisional: {report['provisional_dates']} (excluded from training)")
    print(f"last final : {last_final.date()}   forecast frame: {fut.index.min().date()} .. {fut.index.max().date()} "
          f"({len(fut)} days)")
    print(f"january tbl: {len(jan)} rows, forecast row = {jan.index.max()} (horizon {jan['horizon_days'].iloc[-1]} d)")
    print(f"written to : {out_dir.resolve()}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["build"])
    p.add_argument("--raw", type=Path, default=RAW_DEFAULT, help="raw daily parquet from load_kienstock.py")
    p.add_argument("--out", type=Path, default=OUT_DEFAULT, help="output folder")
    p.add_argument("--max-gap", type=int, default=MAX_GAP_DAYS, help="longest gap (days) to interpolate")
    p.add_argument("--target-year", type=int, default=TARGET_YEAR, help="the January to predict")
    p.add_argument("--issue-date", default=None, help="YYYY-MM-DD; default = last observation (capped at 31 Dec before the target)")
    p.add_argument("--jan-max-missing", type=int, default=JAN_MAX_MISSING_DAYS,
                   help="unobserved days a past January may have and still be a training target (0 = strict)")
    a = p.parse_args()
    build(a.raw, a.out, a.max_gap, a.target_year, a.issue_date, a.jan_max_missing)


if __name__ == "__main__":
    main()
