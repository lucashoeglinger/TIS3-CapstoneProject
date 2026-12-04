#!/usr/bin/env python3
"""Kienstock processing pipeline.

raw daily Parquet (from load_kienstock.py)
    -> 1. load      read + normalise the index
    -> 2. validate  quality report (gaps, seams, ranges, jumps)
    -> 3. clean     full daily calendar, drop provisional day, fill short gaps
    -> 4. features  climatology, anomaly, lags, rolling stats, calendar
    -> 5. january   one row per year: January target + predictors known on the issue date
    -> 6. future    empty frame for the forecast period (last obs + 1 .. 2027-01-31)

Run (from the folder that holds the raw parquet):
    uv run python process_kienstock.py build
    uv run python process_kienstock.py build --raw data/kienstock_daily.parquet --out processed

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

LEVEL_RANGE_CM = (0.0, 1500.0)   # physically plausible gauge readings at Kienstock
MAX_GAP_DAYS = 3                 # interpolate gaps up to this length, leave longer ones NaN
JUMP_FLAG_CM = 150.0             # day-to-day change that is only REPORTED (floods are real!)

CLIM_START, CLIM_END = "1976-01-01", "2023-12-31"   # reference period for the climatology
CLIM_SMOOTH_DAYS = 15            # circular smoothing of the day-of-year mean
TARGET_MONTH = 1                 # January
FORECAST_END = "2027-01-31"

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

    missing = {"level_cm", "provisional"} - set(df.columns)
    if missing:
        raise ValueError(f"raw file lacks required columns: {sorted(missing)}")
    if df.index.has_duplicates:
        raise ValueError("raw file has duplicate dates - the loader should give one row per day")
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
    if "flow_m3s" in df.columns:
        report["flow_m3s"] = int(df["flow_m3s"].notna().sum())
    return report


# ----------------------------------------------------------------------------
# Clean
# ----------------------------------------------------------------------------
def clean(df: pd.DataFrame, max_gap: int = MAX_GAP_DAYS) -> pd.DataFrame:
    """Full daily calendar, one clean level column, explicit flags for what was changed."""
    full = pd.date_range(df.index.min(), df.index.max(), freq="D", name="date")
    df = df.reindex(full)

    lvl_raw = df["level_cm"].astype("float64")
    lo, hi = LEVEL_RANGE_CM
    lvl = lvl_raw.mask((lvl_raw < lo) | (lvl_raw > hi))          # impossible values -> NaN

    provisional = df["provisional"].astype("boolean").fillna(False).astype(bool)
    final = lvl.mask(provisional)                                  # partial-day values are not training data

    # fill only gaps that are entirely <= max_gap days long (interpolate(limit=) would
    # fill the first N days of a LONG gap, which is not what we want)
    isna = final.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    fillable = isna & (run_len <= max_gap)
    interp = final.interpolate(method="time", limit_area="inside")
    level = final.where(~fillable, interp)

    out = pd.DataFrame(index=full)
    out["level_cm"] = level
    out["level_imputed"] = fillable & level.notna()
    out["level_provisional_cm"] = lvl.where(provisional)           # kept for display, never for training
    out["provisional"] = provisional
    if "level_cm_src" in df.columns:
        out["level_src"] = df["level_cm_src"].astype("object").where(~out["level_imputed"], "interpolated")
    if "flow_m3s" in df.columns:
        out["flow_m3s"] = df["flow_m3s"].astype("float64")         # almost empty - not used downstream

    assert out.index.is_unique and out.index.is_monotonic_increasing
    return out


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
def _doy365(idx: pd.DatetimeIndex) -> np.ndarray:
    """Day of year on a 365-day axis (29 Feb shares the bin of 28 Feb)."""
    doy = idx.dayofyear.to_numpy()
    return np.where(idx.is_leap_year & (doy > 59), doy - 1, doy)


def fit_climatology(level: pd.Series, start: str, end: str, smooth: int = CLIM_SMOOTH_DAYS) -> pd.DataFrame:
    """Smoothed day-of-year mean/std over [start, end]. Call again with an earlier `end` in
    every backtest fold, otherwise the climatology sees the future."""
    ref = level.loc[start:end].dropna()
    doy = pd.Series(_doy365(ref.index), index=ref.index)
    mean = ref.groupby(doy).mean().reindex(range(1, 366))
    std = ref.groupby(doy).std().reindex(range(1, 366))

    def circ_smooth(s: pd.Series, win: int) -> pd.Series:
        pad = win
        ext = pd.concat([s.iloc[-pad:], s, s.iloc[:pad]])
        sm = ext.rolling(win, center=True, min_periods=1).mean().iloc[pad:-pad]
        sm.index = s.index
        return sm

    return pd.DataFrame({"clim_mean": circ_smooth(mean, smooth), "clim_std": circ_smooth(std, 31)})


def add_features(df: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    doy = _doy365(out.index)
    out["clim_cm"] = clim["clim_mean"].reindex(doy).to_numpy()
    out["clim_std_cm"] = clim["clim_std"].reindex(doy).to_numpy()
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


def january_table(feat: pd.DataFrame) -> pd.DataFrame:
    """One row per target year. Predictors are taken on the 'issue date' = the same month/day as
    the last final observation (e.g. 3 Dec), one year earlier than the target January.
    The newest row has NaN targets: that is the row you predict."""
    issue = feat["level_cm"].last_valid_index()
    first_year = feat.index.min().year + 1
    rows = []
    for year in range(first_year, issue.year + 2):
        issue_date = pd.Timestamp(year - 1, issue.month, issue.day)
        if issue_date not in feat.index or pd.isna(feat.at[issue_date, "level_cm"]):
            continue
        jan = feat.loc[f"{year}-{TARGET_MONTH:02d}-01":f"{year}-{TARGET_MONTH:02d}-31"]
        jl, ja = jan["level_cm"], jan["anom_cm"]
        complete = jl.notna().sum() >= 28
        row = {
            "target_year": year,
            "issue_date": issue_date,
            "horizon_days": (pd.Timestamp(year, TARGET_MONTH, 1) - issue_date).days,
            "jan_mean": jl.mean() if complete else np.nan,
            "jan_median": jl.median() if complete else np.nan,
            "jan_min": jl.min() if complete else np.nan,
            "jan_max": jl.max() if complete else np.nan,
            "jan_anom_mean": ja.mean() if complete else np.nan,
            "jan_n_valid": int(jl.notna().sum()),
        }
        row.update({f"x_{c}": feat.at[issue_date, c] for c in PREDICTORS})
        rows.append(row)
    return pd.DataFrame(rows).set_index("target_year")


# ----------------------------------------------------------------------------
# Future frame
# ----------------------------------------------------------------------------
def future_frame(feat: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    last = feat["level_cm"].last_valid_index()
    idx = pd.date_range(last + pd.Timedelta(days=1), FORECAST_END, freq="D", name="date")
    doy = _doy365(idx)
    fut = pd.DataFrame(index=idx)
    fut["clim_cm"] = clim["clim_mean"].reindex(doy).to_numpy()
    fut["clim_std_cm"] = clim["clim_std"].reindex(doy).to_numpy()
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


def build(raw: Path, out_dir: Path, max_gap: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw(raw)
    report = validate(df)
    clean_df = clean(df, max_gap)
    clim = fit_climatology(clean_df["level_cm"], CLIM_START, CLIM_END)
    feat = add_features(clean_df, clim)
    jan = january_table(feat)
    fut = future_frame(feat, clim)

    last_final = clean_df["level_cm"].last_valid_index()
    report["clean"] = {
        "last_final_date": str(last_final.date()),
        "imputed_days": int(clean_df["level_imputed"].sum()),
        "level_nan_after_clean": int(clean_df["level_cm"].isna().sum()),
        "climatology_period": [CLIM_START, CLIM_END],
        "max_gap_days": max_gap,
    }
    report["january_table"] = {
        "rows": int(len(jan)),
        "forecast_row_year": int(jan.index.max()),
        "horizon_days_at_forecast_row": int(jan["horizon_days"].iloc[-1]),
    }

    write_parquet(clean_df, out_dir / "kienstock_clean.parquet")
    write_parquet(feat, out_dir / "kienstock_features.parquet")
    write_parquet(jan, out_dir / "kienstock_january.parquet")
    write_parquet(fut, out_dir / "kienstock_future.parquet")
    write_parquet(clim, out_dir / "kienstock_climatology.parquet")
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
    a = p.parse_args()
    build(a.raw, a.out, a.max_gap)


if __name__ == "__main__":
    main()
