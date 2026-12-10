"""Tests for load_kienstock.py.

No test touches the network: HTTP is replaced by a fake `get`, and all file paths
(RAW, SNAPSHOTS, DAILY) are redirected into pytest's tmp_path.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

import utils.load_kienstock as lk

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
EHYD_TEXT = """\
Messstelle: Kienstock
HZB-Nummer: 207357
Pegelnullpunkt:
01.01.1900;190,25;
Werte:
01.01.2023 00:00:00;250,5;
01.01.2023 12:00:00;251,5;
02.01.2023 00:00:00;260;
03.01.2023 00:00:00;Lücke;
"""


class FakeResponse:
    def __init__(self, *, content: bytes = b"", payload: dict | None = None):
        self.content = content
        self._payload = payload

    def json(self):
        return self._payload


def ogc_feature(hzb=lk.HZB, parameter="W", wert=312.0, unit="cm",
                ts="2026-12-08T10:00:00+01:00"):
    return {"properties": {"hzbnr": hzb, "parameter": parameter, "wert": wert,
                           "einheit": unit, "zeitpunkt": ts}}


def ogc_payload(*features, matched=None):
    return {"features": list(features), "numberReturned": len(features),
            "numberMatched": len(features) if matched is None else matched}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def test_to_daily_means_per_day_and_drops_nan():
    idx = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 12:00", "2024-01-02 06:00", "2024-01-03 06:00"])
    s = pd.Series([10.0, 20.0, 30.0, np.nan], index=idx, name="level_cm")
    out = lk.to_daily(s)
    assert out.name == "level_cm"
    assert out.index.name == "date"
    assert out.to_dict() == {pd.Timestamp("2024-01-01"): 15.0, pd.Timestamp("2024-01-02"): 30.0}


def test_write_parquet_atomic_roundtrip_and_no_tmp_left(tmp_path):
    target = tmp_path / "nested" / "dir" / "x.parquet"
    df = pd.DataFrame({"a": [1, 2, 3]})
    lk.write_parquet_atomic(df, target, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(target), df)
    assert not list(target.parent.glob("*.tmp"))


def test_write_parquet_atomic_failed_write_keeps_old_file(tmp_path):
    target = tmp_path / "x.parquet"
    good = pd.DataFrame({"a": [1, 2, 3]})
    lk.write_parquet_atomic(good, target, index=False)

    class Boom:
        def to_parquet(self, *a, **k):
            raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        lk.write_parquet_atomic(Boom(), target)
    pd.testing.assert_frame_equal(pd.read_parquet(target), good)


# ----------------------------------------------------------------------------
# Source 1: eHYD parsing
# ----------------------------------------------------------------------------
def test_parse_ehyd_splits_header_and_data():
    header, s = lk.parse_ehyd(EHYD_TEXT.encode("utf-8"), "level_cm")
    # header = everything before "Werte:"; the Pegelnullpunkt table must NOT leak into the data
    assert "Messstelle: Kienstock" in header
    assert "01.01.1900;190,25;" in header
    assert s.index.min() == pd.Timestamp("2023-01-01 00:00:00")
    assert pd.Timestamp("1900-01-01") not in s.index
    assert s.name == "level_cm"
    assert len(s) == 4


def test_parse_ehyd_decimal_comma_and_gap_marker():
    _, s = lk.parse_ehyd(EHYD_TEXT.encode("utf-8"), "level_cm")
    assert s.loc["2023-01-01 00:00:00"] == 250.5
    assert s.loc["2023-01-02"].iloc[0] == 260.0
    assert np.isnan(s.loc["2023-01-03"].iloc[0])  # "Lücke" -> NaN


def test_parse_ehyd_falls_back_to_cp1252():
    raw = EHYD_TEXT.encode("cp1252")  # 'ü' is byte 0xFC: invalid UTF-8
    with pytest.raises(UnicodeDecodeError):
        raw.decode("utf-8")
    _, s = lk.parse_ehyd(raw, "level_cm")
    assert len(s) == 4


def test_parse_ehyd_rows_without_time_default_to_midnight():
    text = "Werte:\n05.03.2020;123,0;\n06.03.2020;124,0;\n"
    _, s = lk.parse_ehyd(text.encode(), "level_cm")
    assert list(s.index) == [pd.Timestamp("2020-03-05"), pd.Timestamp("2020-03-06")]
    assert list(s.values) == [123.0, 124.0]


def test_parse_ehyd_without_marker_warns_but_still_parses():
    text = "some header line\n01.01.2023 00:00:00;1,5;\n"
    with pytest.warns(UserWarning, match="Werte"):
        header, s = lk.parse_ehyd(text.encode(), "level_cm")
    assert header == ["some header line"]
    assert s.iloc[0] == 1.5


def test_parse_ehyd_no_data_rows_raises():
    with pytest.raises(ValueError, match="no data rows"):
        lk.parse_ehyd(b"Messstelle: X\nWerte:\n", "level_cm")


def _zip_bytes(members: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, content in members.items():
            z.writestr(name, content)
    return buf.getvalue()


def test_parse_ehyd_reads_zip_and_ignores_folders_and_readme():
    raw = _zip_bytes({"export/": "", "export/data.csv": EHYD_TEXT, "readme.txt": "hello"})
    _, s = lk.parse_ehyd(raw, "level_cm")
    assert len(s) == 4


@pytest.mark.parametrize("names, expected", [
    (["a/", "data.csv"], "data.csv"),
    (["data.TXT"], "data.TXT"),                  # .txt only as a fallback, case-insensitive
    (["notes.txt", "data.csv"], "data.csv"),     # .csv wins over .txt
])
def test_pick_member(names, expected):
    assert lk._pick_member(names) == expected


def test_pick_member_ambiguous_or_missing_fails_loudly():
    with pytest.raises(ValueError, match="Several"):
        lk._pick_member(["a.csv", "b.csv"])
    with pytest.raises(ValueError, match="No .csv/.txt"):
        lk._pick_member(["image.png", "folder/"])


# ----------------------------------------------------------------------------
# Source 1: eHYD download + cache
# ----------------------------------------------------------------------------
def test_load_ehyd_caches_raw_download(tmp_path, monkeypatch, capsys):
    calls = []

    def fake_get(url, **params):
        calls.append((url, params))
        return FakeResponse(content=EHYD_TEXT.encode("utf-8"))

    monkeypatch.setattr(lk, "RAW", tmp_path / "raw")
    monkeypatch.setattr(lk, "get", fake_get)

    df = lk.load_ehyd()
    assert len(calls) == 1
    assert calls[0][1] == {"id": lk.HZB, "file": 2}
    # 2023-01-01 has two readings (250.5, 251.5) -> daily mean 251.0
    assert df.loc["2023-01-01", "level_cm"] == 251.0
    assert df.index.name == "date"

    lk.load_ehyd()
    assert len(calls) == 1          # second call: served from the cache
    lk.load_ehyd(force=True)
    assert len(calls) == 2          # force=True: downloads again


# ----------------------------------------------------------------------------
# Source 2: DanubeAlert
# ----------------------------------------------------------------------------
def test_parse_danubealert_keeps_utc_calendar_date():
    payload = {"data": [
        {"observed_at": "2024-01-01T00:00:00Z", "level_cm": "250.5"},
        {"observed_at": "2024-01-02T00:00:00Z", "level_cm": 260},
        {"observed_at": "2024-01-03T00:00:00Z", "level_cm": None},   # missing value is dropped
    ]}
    df = lk.parse_danubealert(payload)
    assert list(df.columns) == ["level_cm"]
    assert df["level_cm"].to_dict() == {pd.Timestamp("2024-01-01"): 250.5,
                                       pd.Timestamp("2024-01-02"): 260.0}


@pytest.mark.parametrize("payload", [{}, {"data": []}])
def test_parse_danubealert_empty_payload(payload):
    assert lk.parse_danubealert(payload).empty


def test_load_danubealert_request_and_raw_dump(tmp_path, monkeypatch):
    seen = {}

    def fake_get(url, **params):
        seen["url"], seen["params"] = url, params
        return FakeResponse(content=b'{"data": []}',
                            payload={"data": [{"observed_at": "2024-01-01T00:00:00Z", "level_cm": 1}]})

    monkeypatch.setattr(lk, "RAW", tmp_path / "raw")
    monkeypatch.setattr(lk, "get", fake_get)
    df = lk.load_danubealert()

    assert seen["url"] == lk.DANUBEALERT_URL
    assert seen["params"]["interval"] == "daily"
    assert seen["params"]["from"] == f"{lk.DANUBEALERT_FROM}T00:00:00Z"
    assert seen["params"]["to"].endswith("Z")
    assert (tmp_path / "raw" / "danubealert_latest.json").exists()
    assert len(df) == 1


# ----------------------------------------------------------------------------
# Source 3: OGC snapshot
# ----------------------------------------------------------------------------
def test_parse_snapshot_maps_parameters_and_normalises_units():
    payload = ogc_payload(
        ogc_feature(parameter="W", wert=312.0, unit="cm"),
        ogc_feature(parameter="Q", wert=1450.0, unit="m³/s"),   # superscript three
    )
    df = lk.parse_snapshot(payload)
    got = df.set_index("column")["value"].to_dict()
    assert got == {"level_cm": 312.0, "flow_m3s": 1450.0}
    # +01:00 -> stored in UTC
    assert (df["ts_utc"] == pd.Timestamp("2026-12-08T09:00:00Z")).all()


def test_parse_snapshot_filters_other_stations_and_bad_rows():
    payload = ogc_payload(
        ogc_feature(hzb=999999),                       # other station
        ogc_feature(wert=None),                        # no value
        ogc_feature(ts=None),                          # no timestamp
        ogc_feature(parameter="W", wert=0.0),          # a real zero must be kept
    )
    df = lk.parse_snapshot(payload)
    assert len(df) == 1
    assert df["value"].iloc[0] == 0.0


def test_parse_snapshot_unknown_parameter_warns_and_is_ignored():
    payload = ogc_payload(ogc_feature(parameter="T", unit="°C"))
    with pytest.warns(UserWarning, match="unknown parameter"):
        df = lk.parse_snapshot(payload)
    assert df.empty
    assert list(df.columns) == ["ts_utc", "column", "value"]


def test_parse_snapshot_warns_when_result_is_paged():
    payload = ogc_payload(ogc_feature(), matched=1000)
    with pytest.warns(UserWarning, match="more features"):
        lk.parse_snapshot(payload)


@pytest.fixture
def snapshot_env(tmp_path, monkeypatch):
    """Redirect the snapshot store and let the test choose what the 'API' returns."""
    monkeypatch.setattr(lk, "SNAPSHOTS", tmp_path / "clean" / "snapshots.parquet")
    state = {"payload": ogc_payload()}
    monkeypatch.setattr(lk, "get", lambda url, **p: FakeResponse(payload=state["payload"]))
    return state


def test_collect_snapshot_is_append_only_and_deduplicated(snapshot_env):
    snapshot_env["payload"] = ogc_payload(ogc_feature(wert=300.0, ts="2026-12-08T10:00:00Z"))
    lk.collect_snapshot()
    lk.collect_snapshot()                                   # same reading again -> no duplicate
    assert len(pd.read_parquet(lk.SNAPSHOTS)) == 1

    snapshot_env["payload"] = ogc_payload(ogc_feature(wert=305.0, ts="2026-12-08T10:15:00Z"))
    lk.collect_snapshot()                                   # new timestamp -> appended
    stored = pd.read_parquet(lk.SNAPSHOTS)
    assert list(stored["value"]) == [300.0, 305.0]          # old reading is still there

    snapshot_env["payload"] = ogc_payload(ogc_feature(wert=301.0, ts="2026-12-08T10:00:00Z"))
    lk.collect_snapshot()                                   # same timestamp, corrected value -> last wins
    stored = pd.read_parquet(lk.SNAPSHOTS)
    assert len(stored) == 2
    assert stored.sort_values("ts_utc")["value"].tolist() == [301.0, 305.0]


def test_collect_snapshot_without_data_creates_nothing(snapshot_env, capsys):
    snapshot_env["payload"] = ogc_payload(ogc_feature(hzb=1))   # not our station
    lk.collect_snapshot()
    assert not lk.SNAPSHOTS.exists()
    assert "no current value" in capsys.readouterr().out


def test_snapshots_daily_without_store_is_empty(snapshot_env):
    assert lk.snapshots_daily().empty


def test_snapshots_daily_uses_vienna_calendar_day_and_averages(snapshot_env):
    rows = pd.DataFrame({
        "ts_utc": pd.to_datetime(["2026-12-31T23:30:00Z",     # 00:30 on 1 Jan in Vienna!
                                  "2027-01-01T10:00:00Z",
                                  "2027-01-01T12:00:00Z"], utc=True),
        "column": ["level_cm"] * 3,
        "value": [100.0, 200.0, 300.0],
    })
    lk.write_parquet_atomic(rows, lk.SNAPSHOTS, index=False)
    daily = lk.snapshots_daily()
    assert list(daily.index) == [pd.Timestamp("2027-01-01")]
    assert daily.loc["2027-01-01", "level_cm"] == 200.0       # mean of all three
    assert daily.columns.name is None


# ----------------------------------------------------------------------------
# Merge + seam check
# ----------------------------------------------------------------------------
D = pd.to_datetime


def test_merge_by_priority_takes_first_available_and_records_source():
    ehyd = pd.DataFrame({"level_cm": [100.0, np.nan]}, index=D(["2023-12-30", "2023-12-31"]))
    danube = pd.DataFrame({"level_cm": [999.0, 200.0, 210.0]}, index=D(["2023-12-30", "2023-12-31", "2024-01-01"]))
    snap = pd.DataFrame({"level_cm": [555.0], "flow_m3s": [1500.0]}, index=D(["2024-01-01"]))

    out = lk.merge_by_priority([("ehyd", ehyd), ("danubealert", danube), ("ogc_snapshot", snap)],
                               ["level_cm", "flow_m3s"])

    assert out["level_cm"].tolist() == [100.0, 200.0, 210.0]       # eHYD wins on the 30th, gap filled by DanubeAlert
    assert out["level_cm_src"].tolist() == ["ehyd", "danubealert", "danubealert"]
    # flow exists in the snapshot source only; the other sources lack the column entirely
    assert out["flow_m3s"].isna().tolist() == [True, True, False]
    assert out["flow_m3s_src"].iloc[2] == "ogc_snapshot"
    assert pd.isna(out["flow_m3s_src"].iloc[0])
    assert out.index.is_monotonic_increasing and out.index.name == "date"


def test_seam_report_reports_difference_on_overlap(capsys):
    ehyd = pd.DataFrame({"level_cm": [100.0, 110.0]}, index=D(["2023-12-30", "2023-12-31"]))
    danube = pd.DataFrame({"level_cm": [112.0, 130.0]}, index=D(["2023-12-31", "2024-01-01"]))
    lk.seam_report(ehyd, danube)
    out = capsys.readouterr().out
    assert "1 overlapping days" in out
    assert "+2.0 cm" in out


def test_seam_report_warns_when_sources_do_not_overlap(capsys):
    ehyd = pd.DataFrame({"level_cm": [100.0]}, index=D(["2023-12-30"]))
    danube = pd.DataFrame({"level_cm": [100.0]}, index=D(["2024-01-02"]))
    lk.seam_report(ehyd, danube)
    assert "do not overlap" in capsys.readouterr().out


def test_seam_report_silent_if_column_missing(capsys):
    lk.seam_report(pd.DataFrame(), pd.DataFrame())
    assert capsys.readouterr().out == ""


# ----------------------------------------------------------------------------
# End to end: build() with all three sources faked at the HTTP layer
# ----------------------------------------------------------------------------
def test_build_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lk, "RAW", tmp_path / "raw")
    monkeypatch.setattr(lk, "SNAPSHOTS", tmp_path / "clean" / "snapshots.parquet")
    monkeypatch.setattr(lk, "DAILY", tmp_path / "clean" / "kienstock_daily.parquet")

    now_utc = pd.Timestamp.now(tz="UTC")
    ehyd_text = "Werte:\n30.12.2023 00:00:00;300,0;\n31.12.2023 00:00:00;310,0;\n"
    danube = {"data": [{"observed_at": "2023-12-31T00:00:00Z", "level_cm": 312},    # overlaps with eHYD
                       {"observed_at": "2024-01-01T00:00:00Z", "level_cm": 320}]}
    ogc = ogc_payload(ogc_feature(wert=400.0, ts=now_utc.isoformat()),
                      ogc_feature(parameter="Q", wert=1500.0, unit="m³/s", ts=now_utc.isoformat()))

    def fake_get(url, **params):
        if url == lk.EHYD_URL:
            return FakeResponse(content=ehyd_text.encode())
        if url == lk.DANUBEALERT_URL:
            return FakeResponse(content=b"{}", payload=danube)
        if url == lk.OGC_ITEMS:
            return FakeResponse(payload=ogc)
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(lk, "get", fake_get)
    daily = lk.build()

    on_disk = lk.load_dataset()
    pd.testing.assert_frame_equal(on_disk, daily, check_freq=False)

    # one row per calendar day, gaps visible as NaN
    assert on_disk.index.is_unique
    assert on_disk.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()
    assert on_disk.index.min() == pd.Timestamp("2023-12-30")

    # priority: eHYD beats DanubeAlert on the overlap day, DanubeAlert covers 2024
    assert on_disk.loc["2023-12-31", "level_cm"] == 310.0
    assert on_disk.loc["2023-12-31", "level_cm_src"] == "ehyd"
    assert on_disk.loc["2024-01-01", "level_cm_src"] == "danubealert"
    assert on_disk.loc["2024-01-02", "level_cm"] != on_disk.loc["2024-01-02", "level_cm"]   # NaN gap

    # today comes from the snapshot and is flagged provisional; yesterday is not
    today = pd.Timestamp.now(tz=lk.TZ).tz_localize(None).normalize()
    assert on_disk.loc[today, "level_cm_src"] == "ogc_snapshot"
    assert on_disk.loc[today, "flow_m3s"] == 1500.0
    assert bool(on_disk.loc[today, "provisional"]) is True
    assert not on_disk.loc[: today - pd.Timedelta(days=1), "provisional"].any()

    assert "Seam check on 1 overlapping days" in capsys.readouterr().out
