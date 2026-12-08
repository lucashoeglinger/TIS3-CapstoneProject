#!/usr/bin/env python3
"""Kienstock (HZB 207357): one daily dataset from three sources, stored as Parquet.

Sources (priority order when several have a value for the same day):
  1. eHYD CSV              official history, up to the end of 2023
  2. DanubeAlert API       daily water level 2024 -> today
  3. OGC API pegel_aktuell ONE current reading per call (no history!), so we collect
                           snapshots ourselves and average them per day

Usage:
    python load_kienstock.py snapshot   # store one current reading (cron: every 15-60 min)
    python load_kienstock.py build      # snapshot + refresh all sources + rebuild daily Parquet
"""
from __future__ import annotations

import io
import re
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
HZB = 207357  # Kienstock
TZ = "Europe/Vienna"

OGC_ITEMS = "https://gis.lfrz.gv.at/api/geodata/i000501/ogc/features/v1/collections/pegel_aktuell/items"
EHYD_URL = "https://ehyd.gv.at/services/MessstellenExtraData/owf"
DANUBEALERT_URL = "https://danubealert.com/api/v1/stations/kienstock/observations"

EHYD_FILES = {"level_cm": 2}

# Start BEFORE eHYD ends, so the two sources overlap and the seam can be checked.
DANUBEALERT_FROM = "2023-01-01"

# (pegel_aktuell "parameter", normalised "einheit") -> column name
SNAPSHOT_COLUMNS = {("Q", "m3/s"): "flow_m3s", ("W", "cm"): "level_cm"}
COLUMNS = ["level_cm", "flow_m3s"]

ROOT = Path(__file__).resolve().parent.parent  # script is in <root>/utils/, data in <root>/data/
RAW = ROOT / "data/raw"
CLEAN = ROOT / "data/clean"
SNAPSHOTS = CLEAN / "snapshots.parquet"
DAILY = CLEAN / "kienstock_daily.parquet"


# ----------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------
def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "Mozilla/5.0 (TIS3 capstone project)"
    retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


SESSION = _make_session()


def get(url: str, **params) -> requests.Response:
    r = SESSION.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def to_daily(s: pd.Series) -> pd.Series:
    """Mean per calendar day. Index must be tz-naive. Safe if already daily."""
    s = s.dropna()
    return s.groupby(s.index.normalize()).mean().rename_axis("date").rename(s.name)


def write_parquet_atomic(df: pd.DataFrame, path: Path, **kwargs) -> None:
    """Write to <path>.tmp, then rename over <path>: a crash mid-write never
    leaves a half-written or deleted file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, compression="zstd", **kwargs)
    tmp.replace(path)


# ----------------------------------------------------------------------------
# Source 1: eHYD CSV (history)
# ----------------------------------------------------------------------------
_ROW = re.compile(r"^\s*(\d{2}\.\d{2}\.\d{4})(?:\s+(\d{2}:\d{2}:\d{2}))?\s*;\s*([^;]*)")


def _pick_member(names: list[str]) -> str:
    """The data file inside a zip: no folder entries, a .csv (else a .txt).
    Folders or a readme next to it are ignored; if it is still ambiguous, fail loudly."""
    files = [n for n in names if not n.endswith("/")]
    for ext in (".csv", ".txt"):
        hits = [n for n in files if n.lower().endswith(ext)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"Several {ext} files in the zip, cannot tell which is the data: {hits}")
    raise ValueError(f"No .csv/.txt file in the zip. Members: {names}")


def parse_ehyd(raw: bytes, column: str) -> tuple[list[str], pd.Series]:
    """Parse an eHYD export. Rows look like 'dd.mm.yyyy HH:MM:SS;123,4;'.
    Everything before the first data row is returned as header lines."""
    if raw[:2] == b"PK":  # sometimes delivered as a zip
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            raw = z.read(_pick_member(z.namelist()))
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")  # eHYD files are usually Windows-1252

    lines = text.splitlines()
    # Real measurements start after the "Werte:" line. The header also contains a
    # table (Pegelnullpunkt: date;height in m u.A.) that looks like data rows.
    marker = next((i for i, l in enumerate(lines) if l.strip().lower().startswith("werte")), None)
    header = [l.strip() for l in lines[:marker] if l.strip()] if marker is not None else []
    stamps, values = [], []
    for line in lines[marker + 1:] if marker is not None else lines:
        m = _ROW.match(line)
        if m:
            stamps.append(f"{m[1]} {m[2] or '00:00:00'}")
            values.append(m[3].strip().replace(",", "."))  # decimal comma
        elif marker is None and not stamps and line.strip():
            header.append(line.strip())
    if marker is None:
        warnings.warn("eHYD file: no 'Werte:' marker found; header rows may have been read as data.")

    if not stamps:
        raise ValueError("eHYD file contains no data rows (wrong file, or a readme instead of data?)")
    index = pd.to_datetime(stamps, format="%d.%m.%Y %H:%M:%S")
    # gap markers such as "Lücke" become NaN
    s = pd.Series(pd.to_numeric(values, errors="coerce"), index=index, name=column)
    return header, s


def load_ehyd(force: bool = False) -> pd.DataFrame:
    """Historical data changes rarely, so the raw download is cached on disk."""
    RAW.mkdir(parents=True, exist_ok=True)
    cols = {}
    for column, file_id in EHYD_FILES.items():
        path = RAW / f"ehyd_{HZB}_file{file_id}.raw"
        fresh = force or not path.exists()
        if fresh:
            path.write_bytes(get(EHYD_URL, id=HZB, file=file_id).content)
        header, s = parse_ehyd(path.read_bytes(), column)
        cols[column] = to_daily(s)
        print(f"eHYD file={file_id} -> {column}: {len(cols[column])} days, "
              f"{cols[column].index.min().date()} .. {cols[column].index.max().date()}")
    return pd.DataFrame(cols)


# ----------------------------------------------------------------------------
# Source 2: DanubeAlert (2024 -> today, daily water level)
# ----------------------------------------------------------------------------
def parse_danubealert(payload: dict) -> pd.DataFrame:
    df = pd.DataFrame(payload.get("data", []))
    if df.empty:
        return pd.DataFrame()
    # timestamps are labelled 00:00Z per day: keep the UTC calendar date as is
    ts = pd.to_datetime(df["observed_at"], utc=True).dt.tz_localize(None)
    s = pd.Series(pd.to_numeric(df["level_cm"], errors="coerce").to_numpy(),
                  index=pd.DatetimeIndex(ts), name="level_cm")
    return to_daily(s).to_frame()


def load_danubealert() -> pd.DataFrame:
    end = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    r = get(DANUBEALERT_URL, interval="daily", to=end, **{"from": f"{DANUBEALERT_FROM}T00:00:00Z"})
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "danubealert_latest.json").write_bytes(r.content)
    df = parse_danubealert(r.json())
    print(f"DanubeAlert: {len(df)} days")
    return df


# ----------------------------------------------------------------------------
# Source 3: OGC API pegel_aktuell (current reading only)
# ----------------------------------------------------------------------------
def parse_snapshot(payload: dict) -> pd.DataFrame:
    if payload.get("numberMatched", 0) > payload.get("numberReturned", 0):
        warnings.warn("pegel_aktuell has more features than were returned: raise 'limit' or page.")
    rows = []
    for f in payload["features"]:
        p = f["properties"]
        if p.get("hzbnr") != HZB or p.get("wert") is None or not p.get("zeitpunkt"):
            continue
        unit = (p.get("einheit") or "").replace("³", "3").strip().lower()
        column = SNAPSHOT_COLUMNS.get((p["parameter"], unit))
        if column is None:
            warnings.warn(f"Ignoring unknown parameter/unit: {p['parameter']!r} / {p.get('einheit')!r}")
            continue
        rows.append({"ts_utc": pd.Timestamp(p["zeitpunkt"]).tz_convert("UTC"),
                     "column": column, "value": float(p["wert"])})
    return pd.DataFrame(rows, columns=["ts_utc", "column", "value"])


def collect_snapshot() -> None:
    """Append the current reading to the snapshot store. This is the ONLY data that
    cannot be re-downloaded later, so it is append-only and deduplicated."""
    new = parse_snapshot(get(OGC_ITEMS, f="json", limit=500).json())
    if new.empty:
        print("Snapshot: no current value for this station.")
        return
    old = pd.read_parquet(SNAPSHOTS) if SNAPSHOTS.exists() else new.iloc[0:0]
    allrows = (pd.concat([old, new], ignore_index=True)
               .drop_duplicates(["ts_utc", "column"], keep="last")
               .sort_values("ts_utc"))
    write_parquet_atomic(allrows, SNAPSHOTS, index=False)
    print(f"Snapshot stored: {new.to_dict('records')} ({len(allrows)} rows in store)")


def snapshots_daily() -> pd.DataFrame:
    if not SNAPSHOTS.exists():
        return pd.DataFrame()
    snap = pd.read_parquet(SNAPSHOTS)
    snap["date"] = snap["ts_utc"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    return (snap.pivot_table(index="date", columns="column", values="value", aggfunc="mean")
            .rename_axis(columns=None))


# ----------------------------------------------------------------------------
# Merge
# ----------------------------------------------------------------------------
def merge_by_priority(sources: list[tuple[str, pd.DataFrame]], columns: list[str]) -> pd.DataFrame:
    """For every day and column take the first available value in source order,
    and remember where it came from (<column>_src)."""
    idx = pd.DatetimeIndex(sorted(set().union(*(df.index for _, df in sources))), name="date")
    out = pd.DataFrame(index=idx)
    for col in columns:
        val = pd.Series(np.nan, index=idx)
        src = pd.Series(pd.NA, index=idx, dtype="string")
        for name, df in sources:
            if col not in df:
                continue
            s = df[col].reindex(idx)
            take = val.isna() & s.notna()
            val[take] = s[take]
            src[take] = name
        out[col] = val
        out[f"{col}_src"] = src
    return out


def seam_report(ehyd: pd.DataFrame, danube: pd.DataFrame, col: str = "level_cm") -> None:
    """Sanity check: do eHYD and DanubeAlert agree on the days where both have data?"""
    if col not in ehyd or col not in danube:
        return
    both = pd.concat([ehyd[col], danube[col]], axis=1, keys=["ehyd", "danube"]).dropna()
    if both.empty:
        print("Seam check: eHYD and DanubeAlert do not overlap, so datum/units are unchecked!")
        return
    d = both["danube"] - both["ehyd"]
    print(f"Seam check on {len(both)} overlapping days: mean diff {d.mean():+.1f} cm, "
          f"max |diff| {d.abs().max():.0f} cm")


def build() -> pd.DataFrame:
    collect_snapshot()
    ehyd, danube, snap = load_ehyd(), load_danubealert(), snapshots_daily()
    seam_report(ehyd, danube)

    daily = merge_by_priority(
        [("ehyd", ehyd), ("danubealert", danube), ("ogc_snapshot", snap)], COLUMNS)
    # expose gaps explicitly: one row per calendar day, NaN where nothing is known
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D", name="date"))
    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    daily["provisional"] = daily.index >= today  # today's mean is still incomplete

    write_parquet_atomic(daily, DAILY)

    print(f"\n{DAILY}: {len(daily)} days, {daily.index.min().date()} .. {daily.index.max().date()}")
    print(daily[COLUMNS].notna().sum().rename("non-missing days").to_string())
    return daily


def load_dataset() -> pd.DataFrame:
    """Use this in notebooks/models."""
    return pd.read_parquet(DAILY)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    {"snapshot": collect_snapshot, "build": build}[cmd]()
