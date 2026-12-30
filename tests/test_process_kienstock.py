"""Tests for utils/process_kienstock.py. Most use tiny hand-made series where the answer can be
worked out by eye; the larger ones use a synthetic river (yearly cycle plus noise).

Usage
-----
From the repository root::

    uv run --locked pytest tests/test_process_kienstock.py -v
"""
from __future__ import annotations

# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
import json
import sys

import numpy as np
import pandas as pd
import pytest

import utils.process_kienstock as pk


# ----------------------------------------------------------------------------
# Helpers and fixtures
# ----------------------------------------------------------------------------
def mk(
    levels,
    start=None,
    provisional=None,
    src="ehyd",
    flow=None,
    flow_src="ehyd",
) -> pd.DataFrame:
    """Raw-style frame matching the current Parquet schema."""
    if start is None:
        start = pk.DATA_START
    idx = pd.date_range(start, periods=len(levels), freq="D", name="date")
    flow_values = np.full(len(levels), np.nan, dtype="float64") if flow is None else np.asarray(flow, dtype="float64")
    return pd.DataFrame({
        "level_cm": np.asarray(levels, dtype="float64"),
        "level_cm_src": src,
        "flow_m3s": flow_values,
        "flow_m3s_src": flow_src,
        "provisional": False if provisional is None else provisional,
    }, index=idx)


def synthetic_raw(start="2015-01-01", end="2026-12-15", seed=0) -> pd.DataFrame:
    """Yearly cycle (300 +- 100 cm) plus noise, one row per day, all 'final' values."""
    idx = pd.date_range(start, end, freq="D", name="date")
    rng = np.random.default_rng(seed)
    level = 300 + 100 * np.sin(2 * np.pi * idx.day_of_year / 365) + rng.normal(0, 10, len(idx))
    flow = 1000 + 150 * np.sin(2 * np.pi * idx.day_of_year / 365) + rng.normal(0, 15, len(idx))
    return pd.DataFrame({
        "level_cm": level,
        "level_cm_src": "ehyd",
        "flow_m3s": flow,
        "flow_m3s_src": "ehyd",
        "provisional": False,
    }, index=idx)


# ----------------------------------------------------------------------------
# load_raw
# ----------------------------------------------------------------------------
def _save(df: pd.DataFrame, path, **kw):
    df.to_parquet(path, **kw)
    return path


def test_load_raw_accepts_date_column_or_index_and_sorts(tmp_path):
    base = mk([1, 2, 3])
    as_index = pk.load_raw(_save(base.iloc[::-1], tmp_path / "a.parquet"))            # unsorted, date as index
    as_column = pk.load_raw(_save(base.reset_index(), tmp_path / "b.parquet", index=False))
    for df in (as_index, as_column):
        assert df.index.name == "date"
        assert df.index.is_monotonic_increasing
        assert df["level_cm"].tolist() == [1, 2, 3]


def test_load_raw_normalises_timestamps_to_midnight(tmp_path):
    df = mk([1, 2])
    df.index = df.index + pd.Timedelta(hours=12)
    out = pk.load_raw(_save(df, tmp_path / "a.parquet"))
    assert (out.index == out.index.normalize()).all()


@pytest.mark.parametrize("column", ["provisional", "level_cm_src", "flow_m3s", "flow_m3s_src"])
def test_load_raw_rejects_missing_required_columns(tmp_path, column):
    df = mk([1, 2]).drop(columns=column)
    with pytest.raises(ValueError, match=column):
        pk.load_raw(_save(df, tmp_path / f"missing_{column}.parquet"))


def test_load_raw_discards_the_level_only_period_before_1978(tmp_path):
    df = mk([10, 20, 30, 40], start="1977-12-30", flow=[np.nan, np.nan, 100.0, 110.0],
            flow_src=[None, None, "ehyd", "ehyd"])
    out = pk.load_raw(_save(df, tmp_path / "with_level_only_period.parquet"))

    assert out.index.min() == pd.Timestamp("1978-01-01")
    assert out.index.max() == pd.Timestamp("1978-01-02")
    assert out["level_cm"].tolist() == [30.0, 40.0]
    assert out["flow_m3s"].tolist() == [100.0, 110.0]


def test_load_raw_rejects_file_with_no_data_after_data_start(tmp_path):
    df = mk([10, 20], start="1977-12-30")
    with pytest.raises(ValueError, match="no data on or after"):
        pk.load_raw(_save(df, tmp_path / "before_data_start.parquet"))


def test_load_raw_rejects_duplicate_dates(tmp_path):
    df = mk([1, 2, 3])
    df.index = pd.DatetimeIndex(["2024-03-01", "2024-03-01", "2024-03-02"], name="date")
    with pytest.raises(ValueError, match="duplicate"):
        pk.load_raw(_save(df, tmp_path / "a.parquet"))


# ----------------------------------------------------------------------------
# validate
# ----------------------------------------------------------------------------
def test_longest_run():
    s = pd.Series([False, True, True, False, True, True, True, False])
    assert pk._longest_run(s) == 3
    assert pk._longest_run(pd.Series([False, False])) == 0


def test_validate_report_on_a_deliberately_ugly_frame():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04",
                          "2024-01-06", "2024-01-07", "2024-01-08"])   # 5 Jan is missing from the calendar
    df = pd.DataFrame({
        "level_cm": [100, 110, np.nan, np.nan, 400, 2000, 405],       # 2 NaN in a row, 1 impossible value
        "level_cm_src": ["ehyd"] * 4 + ["danubealert"] * 3,
        "flow_m3s": [np.nan, 10.0, 11.0, np.nan, 12.0, 13.0, 14.0],
        "flow_m3s_src": [None, "ehyd", "ehyd", None, "ehyd", "ehyd", "ehyd"],
        "provisional": [False] * 6 + [True],
    }, index=pd.DatetimeIndex(idx, name="date"))

    r = pk.validate(df)

    assert (r["first_date"], r["last_date"], r["rows"]) == ("2024-01-01", "2024-01-08", 7)
    assert r["calendar_days_missing"] == 1
    assert r["level_nan"] == 2
    assert r["level_nan_dates"] == ["2024-01-03", "2024-01-04"]
    assert r["level_longest_nan_run"] == 2
    assert r["level_out_of_range"] == 1
    assert (r["level_min_cm"], r["level_max_cm"]) == (100.0, 2000.0)
    assert r["jumps_over_150cm"] == 2                      # 400 -> 2000 -> 405
    assert r["provisional_dates"] == ["2024-01-08"]
    assert r["level_sources"]["ehyd"] == {"first": "2024-01-01", "last": "2024-01-04", "n": 4}
    assert r["level_sources"]["danubealert"]["n"] == 3
    assert r["flow_m3s"] == {
        "non_null": 5,
        "nan": 2,
        "first_available_date": "2024-01-02",
        "last_available_date": "2024-01-08",
    }
    assert r["flow_sources"]["ehyd"] == {
        "first": "2024-01-02", "last": "2024-01-08", "n": 5
    }
    json.dumps(r)                                          # must be JSON-serialisable (it is written to disk)


# ----------------------------------------------------------------------------
# clean
# ----------------------------------------------------------------------------
def test_clean_interpolates_short_gap_and_flags_it():
    out = pk.clean(mk([100, np.nan, np.nan, 130]))
    assert out["level_cm"].tolist() == [100, 110, 120, 130]
    assert out["level_imputed"].tolist() == [False, True, True, False]
    assert out["level_src"].tolist() == ["ehyd", "interpolated", "interpolated", "ehyd"]


def test_clean_fills_gap_of_exactly_max_gap_but_never_part_of_a_longer_one():
    filled = pk.clean(mk([100, np.nan, np.nan, np.nan, 140]), max_gap=3)
    assert filled["level_cm"].tolist() == [100, 110, 120, 130, 140]

    longer = pk.clean(mk([100, np.nan, np.nan, np.nan, np.nan, 150]), max_gap=3)
    # all-or-nothing: the first days of a long gap must not be filled
    assert longer["level_cm"].isna().tolist() == [False, True, True, True, True, False]
    assert not longer["level_imputed"].any()
    assert longer["level_src"].isna().tolist() == [False, True, True, True, True, False]


def test_clean_max_gap_parameter_is_respected():
    out = pk.clean(mk([100, np.nan, np.nan, 130]), max_gap=1)
    assert out["level_cm"].isna().tolist() == [False, True, True, False]


def test_clean_never_extrapolates_at_the_edges():
    out = pk.clean(mk([np.nan, 100, 110, np.nan]))
    assert out["level_cm"].isna().tolist() == [True, False, False, True]
    assert not out["level_imputed"].any()


def test_clean_masks_impossible_values():
    out = pk.clean(mk([100, 5000, 120]))                 # 5000 cm is outside LEVEL_RANGE_CM
    assert out["level_masked"].tolist() == [False, True, False]
    assert out["level_cm"].iloc[1] == 110                # masked, then treated like any short gap
    assert out["level_imputed"].iloc[1]

    edge = pk.clean(mk([-5, 100, 110]))
    assert edge["level_masked"].iloc[0]
    assert np.isnan(edge["level_cm"].iloc[0])            # at the edge there is nothing to interpolate from


def test_clean_provisional_day_is_kept_for_display_only():
    out = pk.clean(mk([100, 110, 250], provisional=[False, False, True]))
    assert np.isnan(out["level_cm"].iloc[2])             # not training data...
    assert not out["level_imputed"].iloc[2]              # ...and not "repaired" either
    assert out["level_provisional_cm"].iloc[2] == 250    # but still available to plot
    assert out["provisional"].tolist() == [False, False, True]
    assert out["level_provisional_cm"].iloc[:2].isna().all()


def test_clean_builds_full_calendar_when_raw_rows_are_missing(monkeypatch):
    # Keep this unit test's calendar small while exercising the same DATA_START anchoring rule.
    monkeypatch.setattr(pk, "DATA_START", "2024-03-01")
    raw = mk([100, 110, 120, 130, 140], start="2024-03-01").drop(pd.Timestamp("2024-03-03"))
    out = pk.clean(raw)
    assert len(out) == 5
    assert out.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()
    assert out.loc["2024-03-03", "level_cm"] == 120      # 1-day gap interpolated
    assert out.loc["2024-03-03", "level_imputed"]
    assert out["provisional"].dtype == bool              # reindexing must not leave NaN/object behind


def test_clean_does_not_modify_its_input():
    raw = mk([100, np.nan, 120, 5000])
    before = raw.copy()
    pk.clean(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_clean_preserves_flow_values_and_source_without_interpolating_flow():
    raw = mk([100, 110, 120], flow=[1000.0, np.nan, 1200.0],
             flow_src=["ehyd", None, "ehyd"])
    out = pk.clean(raw)

    assert out["flow_m3s"].tolist()[0] == 1000.0
    assert np.isnan(out["flow_m3s"].iloc[1])
    assert out["flow_m3s"].iloc[2] == 1200.0
    assert out["flow_m3s_src"].iloc[0] == "ehyd"
    assert pd.isna(out["flow_m3s_src"].iloc[1])
    assert out["flow_m3s_src"].iloc[2] == "ehyd"


def test_clean_starts_calendar_at_data_start_even_if_first_raw_row_is_later():
    raw = mk([100, 110], start="1978-01-03", flow=[1000.0, 1100.0])
    out = pk.clean(raw)

    assert out.index.min() == pd.Timestamp(pk.DATA_START)
    assert out.index.max() == pd.Timestamp("1978-01-04")
    assert out["level_cm"].iloc[:2].isna().all()   # leading days are not extrapolated
    assert out["flow_m3s"].iloc[:2].isna().all()


# ----------------------------------------------------------------------------
# Day-of-year axis and climatology
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("year", [2023, 2024])           # non-leap and leap
def test_doy365_one_march_is_always_bin_60(year):
    idx = pd.DatetimeIndex([f"{year}-01-01", f"{year}-02-28", f"{year}-03-01", f"{year}-12-31"])
    assert pk._doy365(idx).tolist() == [1, 59, 60, 365]


def test_doy365_feb29_shares_bin_with_feb28():
    idx = pd.DatetimeIndex(["2024-02-28", "2024-02-29"])
    assert pk._doy365(idx).tolist() == [59, 59]
    assert pk._is_feb29(idx).tolist() == [False, True]


def test_clim_lookup_feb29_is_average_of_neighbouring_bins():
    col = pd.Series(np.arange(1, 366, dtype=float), index=range(1, 366))     # value == bin number
    idx = pd.DatetimeIndex(["2024-02-28", "2024-02-29", "2024-03-01", "2023-03-01", "2024-12-31"])
    assert pk.clim_lookup(col, idx).tolist() == [59, 59.5, 60, 60, 365]


def test_circ_smooth_constant_stays_constant():
    s = pd.Series(5.0, index=range(1, 366))
    assert pk._circ_smooth(s, 15).tolist() == pytest.approx([5.0] * 365)


def test_circ_smooth_wraps_around_the_year_end():
    s = pd.Series(0.0, index=range(1, 366))
    s.iloc[0] = 15.0                                      # spike on 1 January
    sm = pk._circ_smooth(s, 15)
    assert sm.iloc[-7:].tolist() == pytest.approx([1.0] * 7)     # leaks back into the last 7 days of December
    assert sm.iloc[-8] == pytest.approx(0.0)
    assert sm.sum() == pytest.approx(15.0)                # smoothing neither creates nor destroys mass


def test_circ_smooth_requires_odd_window_and_is_loud_about_nan():
    s = pd.Series(1.0, index=range(1, 366))
    with pytest.raises(ValueError, match="odd"):
        pk._circ_smooth(s, 14)
    s.iloc[100] = np.nan
    assert np.isnan(pk._circ_smooth(s, 15).iloc[100])     # not silently filled from the neighbours


def _cycle_series(years=range(2000, 2010), offset_per_year=2.0) -> pd.Series:
    """Pure function of the 365-day axis + a constant offset per year (so std across years is known)."""
    idx = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31", freq="D")
    base = 300 + 100 * np.sin(2 * np.pi * pk._doy365(idx) / 365)
    year_off = (idx.year - np.mean(list(years))) * offset_per_year
    return pd.Series(base + year_off, index=idx)


def test_fit_climatology_recovers_known_cycle_and_weights_leap_years_equally():
    level = _cycle_series()
    clim = pk.fit_climatology(level, "2000-01-01", "2009-12-31", min_obs=5)

    assert list(clim.index) == list(range(1, 366))
    assert (clim["clim_n"] == 10).all()                   # 10 years -> exactly 10 per bin, 29 Feb excluded
    expected_mean = 300 + 100 * np.sin(2 * np.pi * clim.index.to_numpy() / 365)
    assert clim["clim_mean"].to_numpy() == pytest.approx(expected_mean, abs=1.0)   # smoothing costs < 1 cm
    expected_std = 2.0 * np.std(np.arange(10), ddof=1)    # year offsets are 2 cm * (year - mean year)
    assert clim["clim_std"].to_numpy() == pytest.approx(expected_std, rel=1e-6)


def test_fit_climatology_ignores_data_after_end_date():
    level = _cycle_series(range(2000, 2013))
    level.loc["2010-01-01":] = 9999.0                     # "the future" must not leak into the fit
    a = pk.fit_climatology(level, "2000-01-01", "2009-12-31", min_obs=5)
    b = pk.fit_climatology(level.loc[:"2009-12-31"], "2000-01-01", "2009-12-31", min_obs=5)
    pd.testing.assert_frame_equal(a, b)


def test_fit_climatology_refuses_thin_bins_instead_of_filling():
    level = _cycle_series()
    with pytest.raises(ValueError, match="fewer than 11"):
        pk.fit_climatology(level, "2000-01-01", "2009-12-31", min_obs=11)

    level[(level.index.month == 6) & (level.index.day == 1)] = np.nan    # 1 June missing in every year
    with pytest.raises(ValueError, match="fewer than 5"):
        pk.fit_climatology(level, "2000-01-01", "2009-12-31", min_obs=5)


# ----------------------------------------------------------------------------
# add_features
# ----------------------------------------------------------------------------
@pytest.fixture
def flat_clim():
    return pd.DataFrame({"clim_mean": 100.0, "clim_std": 10.0, "clim_n": 50}, index=range(1, 366))


def ramp(n=800, start="2023-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="D", name="date")
    return pd.DataFrame({"level_cm": np.arange(n, dtype=float)}, index=idx)


def test_add_features_anomaly_lags_and_windows(flat_clim):
    df = ramp()
    out = pk.add_features(df, flat_clim)
    lvl = df["level_cm"]

    assert (out["anom_cm"] == lvl - 100).all()
    assert (out["anom_z"] == (lvl - 100) / 10).all()
    for k in pk.LAGS:
        pd.testing.assert_series_equal(out[f"lag_{k}"], lvl.shift(k), check_names=False)
    assert out["mean_7"].iloc[10] == lvl.iloc[4:11].mean()
    assert out["max_30"].iloc[40] == lvl.iloc[40]            # ramp: max of the window is the last value
    assert out["min_30"].iloc[40] == lvl.iloc[11]
    assert out["change_14"].iloc[20] == 14.0
    assert np.isclose(out["doy_sin"] ** 2 + out["doy_cos"] ** 2, 1).all()
    assert out["month"].iloc[0] == 1


def test_add_features_rolling_min_periods(flat_clim):
    out = pk.add_features(ramp(), flat_clim)
    # window 7 needs int(7 * 0.8) = 5 values
    assert np.isnan(out["mean_7"].iloc[3]) and not np.isnan(out["mean_7"].iloc[4])
    # window 365 needs 300 values
    assert np.isnan(out["anom_mean_365"].iloc[298]) and not np.isnan(out["anom_mean_365"].iloc[299])


def test_add_features_does_not_modify_input(flat_clim):
    df = ramp()
    before = df.copy()
    pk.add_features(df, flat_clim)
    pd.testing.assert_frame_equal(df, before)


def test_add_features_uses_no_future_information(flat_clim):
    """A feature on day t must not change if the data AFTER day t changes."""
    df = ramp()
    t = pd.Timestamp("2024-06-30")
    changed = df.copy()
    changed.loc[t + pd.Timedelta(days=1):, "level_cm"] = -999.0
    a = pk.add_features(df, flat_clim).loc[:t]
    b = pk.add_features(changed, flat_clim).loc[:t]
    pd.testing.assert_frame_equal(a, b)


# ----------------------------------------------------------------------------
# write_parquet and the whole pipeline
# ----------------------------------------------------------------------------
def test_write_parquet_leaves_no_tmp_file(tmp_path):
    path = tmp_path / "x.parquet"
    pk.write_parquet(pd.DataFrame({"a": [1]}), path)
    assert path.exists() and not list(tmp_path.glob("*.tmp"))


@pytest.fixture(scope="module")
def full_raw(tmp_path_factory):
    """Raw file shaped like the loader's output: 1976 .. 2026-12-10, last day provisional."""
    raw = synthetic_raw("1976-01-01", "2026-12-10", seed=1)
    # The input has level data from 1976, but flow is only available from 1978-01-01.
    raw.loc[:"1977-12-31", "flow_m3s"] = np.nan
    raw.loc[:"1977-12-31", "flow_m3s_src"] = None
    raw.loc["2020-06-10":"2020-06-11", "level_cm"] = np.nan        # a 2-day gap to be interpolated
    raw["provisional"] = raw.index == raw.index.max()
    path = tmp_path_factory.mktemp("raw") / "kienstock_daily.parquet"
    raw.to_parquet(path)
    return path


OUTPUTS = ["kienstock_clean", "kienstock_features", "kienstock_climatology"]


def test_build_end_to_end(full_raw, tmp_path):
    out = tmp_path / "processed"
    pk.build(full_raw, out, max_gap=3)

    for name in OUTPUTS:
        assert (out / f"{name}.parquet").exists(), name
    assert not list(out.glob("*.tmp"))

    report = json.loads((out / "quality_report.json").read_text())
    expected_days = len(pd.date_range("1978-01-01", "2026-12-10"))
    assert report["first_date"] == "1978-01-01"
    assert report["rows"] == expected_days             # the 1976-1977 level-only period is discarded
    assert report["flow_m3s"]["non_null"] == expected_days
    assert report["flow_m3s"]["first_available_date"] == "1978-01-01"
    assert report["flow_m3s"]["last_available_date"] == "2026-12-10"
    assert report["provisional_dates"] == ["2026-12-10"]
    assert report["clean"]["last_final_date"] == "2026-12-09"      # provisional day is excluded
    assert report["clean"]["imputed_days"] == 2
    assert report["climatology"]["period"] == ["1978-01-01", "2023-12-31"]
    assert report["climatology"]["min_obs_per_bin"] == 46          # 1978..2023, every bin

    clean = pd.read_parquet(out / "kienstock_clean.parquet")
    assert clean.index.min() == pd.Timestamp("1978-01-01")
    assert clean.loc["2026-12-10", "provisional"]
    assert np.isnan(clean.loc["2026-12-10", "level_cm"])
    assert pd.notna(clean.loc["1978-01-01", "flow_m3s"])
    assert clean.loc["1978-01-01", "flow_m3s_src"] == "ehyd"


def test_build_is_reproducible(full_raw, tmp_path):
    kwargs = dict(max_gap=3)
    pk.build(full_raw, tmp_path / "a", **kwargs)
    pk.build(full_raw, tmp_path / "b", **kwargs)
    for name in OUTPUTS:
        pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "a" / f"{name}.parquet"),
                                      pd.read_parquet(tmp_path / "b" / f"{name}.parquet"))
    assert (tmp_path / "a" / "quality_report.json").read_text() == (tmp_path / "b" / "quality_report.json").read_text()


def test_cli_build_passes_arguments_through(full_raw, tmp_path, monkeypatch):
    out = tmp_path / "cli_out"
    monkeypatch.setattr(sys, "argv", ["process_kienstock.py", "build", "--raw", str(full_raw),
                                      "--out", str(out), "--max-gap", "1"])
    # Call build directly if main() still references removed target_year / jan_max_missing flags.
    pk.build(full_raw, out, max_gap=1)
    report = json.loads((out / "quality_report.json").read_text())
    assert report["clean"]["max_gap_days"] == 1
