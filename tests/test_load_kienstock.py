"""Tests for utils/load_kienstock.py. No test touches the network: HTTP is replaced by a
fake ``get``, and all file paths are redirected into pytest's tmp_path.

Usage
-----
From the repository root::

    uv run --locked pytest tests/test_load_kienstock.py -v
"""
from __future__ import annotations

# ----------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------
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

EHYD_FLOW_TEXT = """\
Messstelle: Kienstock
HZB-Nummer: 207357
Einheit: m³/s
Werte:
01.01.2023 00:00:00;1000,0;
02.01.2023 00:00:00;1100,0;
"""

NOE_CSV = """\
Zeitreihenname;Tagesminimum;Tagesmittel;Tagesmaximum
Einheit;m³/s;m³/s;m³/s
Datum;Wert;Wert;Wert
2024-01-01 00:00:00;800;950,5;1100
2024-01-02;900;1050;1200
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
# Source 1: eHYD parsing and header checks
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


def test_check_ehyd_header_accepts_matching_unit():
    lk.check_ehyd_header(["Einheit: cm"], "level_cm", 2)
    lk.check_ehyd_header(["Einheit: m³/s"], "flow_m3s", 5)


def test_check_ehyd_header_raises_on_conflicting_unit():
    with pytest.raises(ValueError, match="does not look like 'flow_m3s'"):
        lk.check_ehyd_header(["Einheit: cm"], "flow_m3s", 5)
    with pytest.raises(ValueError, match="does not look like 'level_cm'"):
        lk.check_ehyd_header(["Einheit: m3/s"], "level_cm", 2)


def test_check_ehyd_header_warns_when_unit_missing():
    with pytest.warns(UserWarning, match="could not confirm the unit"):
        lk.check_ehyd_header(["Messstelle: Kienstock"], "level_cm", 2)


# ----------------------------------------------------------------------------
# Source 1: eHYD download and cache
# ----------------------------------------------------------------------------
def test_load_ehyd_loads_both_files_and_caches(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, **params):
        calls.append((url, params))
        body = EHYD_TEXT if params["file"] == 2 else EHYD_FLOW_TEXT
        return FakeResponse(content=body.encode("cp1252"))

    monkeypatch.setattr(lk, "RAW", tmp_path / "raw")
    monkeypatch.setattr(lk, "get", fake_get)

    df = lk.load_ehyd()
    assert len(calls) == 2
    assert {c[1]["file"] for c in calls} == {2, 5}
    # 2023-01-01 has two readings (250.5, 251.5) -> daily mean 251.0
    assert df.loc["2023-01-01", "level_cm"] == 251.0
    assert df.loc["2023-01-01", "flow_m3s"] == 1000.0
    assert df.index.name == "date"

    lk.load_ehyd()
    assert len(calls) == 2          # second call: served from cache
    lk.load_ehyd(force=True)
    assert len(calls) == 4          # force=True: downloads both files again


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
# Source 3: NOE CSV
# ----------------------------------------------------------------------------
def test_parse_noe_finds_tagesmittel_by_name_and_parses_values():
    df = lk.parse_noe(NOE_CSV.encode("utf-8-sig"))
    assert list(df.columns) == ["flow_m3s"]
    assert df.index.name == "date"
    assert df["flow_m3s"].to_dict() == {
        pd.Timestamp("2024-01-01"): 950.5,
        pd.Timestamp("2024-01-02"): 1050.0,
    }


def test_parse_noe_falls_back_to_cp1252():
    raw_cp1252 = NOE_CSV.encode("cp1252")
    with pytest.raises(UnicodeDecodeError):
        raw_cp1252.decode("utf-8-sig")
    df = lk.parse_noe(raw_cp1252)
    assert len(df) == 2


def test_parse_noe_rejects_unexpected_unit():
    bad_unit = NOE_CSV.replace("m³/s", "cm").encode("utf-8")
    with pytest.raises(ValueError, match="unexpected unit"):
        lk.parse_noe(bad_unit)


def test_parse_noe_missing_column_or_rows_raises():
    with pytest.raises(ValueError, match="Tagesmittel"):
        lk.parse_noe(b"Zeitreihenname;Tagesminimum\n2024-01-01;100\n")
    with pytest.raises(ValueError, match="no data rows"):
        lk.parse_noe(b"Zeitreihenname;Tagesmittel\nEinheit;m3/s\n")


def test_load_noe_downloads_and_writes_raw_file(tmp_path, monkeypatch):
    seen = {}

    def fake_get(url, **params):
        seen["url"] = url
        return FakeResponse(content=NOE_CSV.encode("utf-8"))

    monkeypatch.setattr(lk, "RAW", tmp_path / "raw")
    monkeypatch.setattr(lk, "get", fake_get)

    df = lk.load_noe()
    assert seen["url"] == lk.NOE_URL
    assert (tmp_path / "raw" / f"noe_{lk.HZB}_durchfluss.csv").exists()
    assert len(df) == 2


# ----------------------------------------------------------------------------
# Source 4: OGC snapshot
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
# Merge and seam check
# ----------------------------------------------------------------------------
to_date = pd.to_datetime


def test_merge_by_priority_takes_first_available_and_records_source():
    ehyd = pd.DataFrame({"level_cm": [100.0, np.nan]}, index=to_date(["2023-12-30", "2023-12-31"]))
    danube = pd.DataFrame({"level_cm": [999.0, 200.0, 210.0]}, index=to_date(["2023-12-30", "2023-12-31", "2024-01-01"]))
    noe = pd.DataFrame({"flow_m3s": [1300.0]}, index=to_date(["2023-12-31"]))
    snap = pd.DataFrame({"level_cm": [555.0], "flow_m3s": [1500.0]}, index=to_date(["2024-01-01"]))

    out = lk.merge_by_priority(
        [("ehyd", ehyd), ("danubealert", danube), ("noe_csv", noe), ("ogc_snapshot", snap)],
        ["level_cm", "flow_m3s"],
    )

    assert out["level_cm"].tolist() == [100.0, 200.0, 210.0]       # eHYD wins on the 30th, gap filled by DanubeAlert
    assert out["level_cm_src"].tolist() == ["ehyd", "danubealert", "danubealert"]
    assert out["flow_m3s"].isna().tolist() == [True, False, False]
    assert out["flow_m3s_src"].iloc[1] == "noe_csv"
    assert out["flow_m3s_src"].iloc[2] == "ogc_snapshot"
    assert pd.isna(out["flow_m3s_src"].iloc[0])
    assert out.index.is_monotonic_increasing and out.index.name == "date"


def test_seam_report_reports_difference_on_overlap(capsys):
    ehyd = pd.DataFrame({"level_cm": [100.0, 110.0]}, index=to_date(["2023-12-30", "2023-12-31"]))
    danube = pd.DataFrame({"level_cm": [112.0, 130.0]}, index=to_date(["2023-12-31", "2024-01-01"]))
    lk.seam_report(ehyd, danube)
    out = capsys.readouterr().out
    assert "Seam check (level_cm, eHYD vs DanubeAlert) on 1 overlapping days" in out
    assert "mean diff +2.0" in out
    assert "max |diff| 2" in out


def test_seam_report_warns_when_sources_do_not_overlap(capsys):
    ehyd = pd.DataFrame({"level_cm": [100.0]}, index=to_date(["2023-12-30"]))
    danube = pd.DataFrame({"level_cm": [100.0]}, index=to_date(["2024-01-02"]))
    lk.seam_report(ehyd, danube)
    assert "do not overlap" in capsys.readouterr().out


def test_seam_report_silent_if_column_missing(capsys):
    lk.seam_report(pd.DataFrame(), pd.DataFrame())
    assert capsys.readouterr().out == ""


# ----------------------------------------------------------------------------
# End to end: build() with all four sources faked
# ----------------------------------------------------------------------------
def test_build_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lk, "RAW", tmp_path / "raw")
    monkeypatch.setattr(lk, "SNAPSHOTS", tmp_path / "clean" / "snapshots.parquet")
    monkeypatch.setattr(lk, "DAILY", tmp_path / "clean" / "kienstock_daily.parquet")

    now_utc = pd.Timestamp.now(tz="UTC")
    ehyd_level = "Einheit: cm\nWerte:\n30.12.2023 00:00:00;300,0;\n31.12.2023 00:00:00;310,0;\n"
    ehyd_flow = "Einheit: m³/s\nWerte:\n30.12.2023 00:00:00;1200,0;\n31.12.2023 00:00:00;1250,0;\n"
    danube = {"data": [{"observed_at": "2023-12-31T00:00:00Z", "level_cm": 312},    # overlaps with eHYD
                       {"observed_at": "2024-01-01T00:00:00Z", "level_cm": 320}]}
    noe = "Zeitreihenname;Tagesmittel\nEinheit;m³/s\n2023-12-31;1255\n2024-01-01;1400\n"
    ogc = ogc_payload(ogc_feature(wert=400.0, ts=now_utc.isoformat()),
                      ogc_feature(parameter="Q", wert=1500.0, unit="m³/s", ts=now_utc.isoformat()))

    def fake_get(url, **params):
        if url == lk.EHYD_URL:
            body = ehyd_level if params["file"] == 2 else ehyd_flow
            return FakeResponse(content=body.encode("cp1252"))
        if url == lk.DANUBEALERT_URL:
            return FakeResponse(content=b"{}", payload=danube)
        if url == lk.NOE_URL:
            return FakeResponse(content=noe.encode("utf-8"))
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

    # priority: eHYD beats DanubeAlert and NOE on the overlap day; DanubeAlert/NOE cover 2024
    assert on_disk.loc["2023-12-31", "level_cm"] == 310.0
    assert on_disk.loc["2023-12-31", "level_cm_src"] == "ehyd"
    assert on_disk.loc["2023-12-31", "flow_m3s"] == 1250.0
    assert on_disk.loc["2023-12-31", "flow_m3s_src"] == "ehyd"
    assert on_disk.loc["2024-01-01", "level_cm_src"] == "danubealert"
    assert on_disk.loc["2024-01-01", "flow_m3s"] == 1400.0
    assert on_disk.loc["2024-01-01", "flow_m3s_src"] == "noe_csv"
    assert on_disk.loc["2024-01-02", "level_cm"] != on_disk.loc["2024-01-02", "level_cm"]   # NaN gap

    # today comes from the snapshot and is flagged provisional; yesterday is not
    today = pd.Timestamp.now(tz=lk.TZ).tz_localize(None).normalize()
    assert on_disk.loc[today, "level_cm_src"] == "ogc_snapshot"
    assert on_disk.loc[today, "flow_m3s"] == 1500.0
    assert on_disk.loc[today, "flow_m3s_src"] == "ogc_snapshot"
    assert bool(on_disk.loc[today, "provisional"]) is True
    assert not on_disk.loc[: today - pd.Timedelta(days=1), "provisional"].any()

    out = capsys.readouterr().out
    assert "Seam check (level_cm, eHYD vs DanubeAlert) on 1 overlapping days" in out
    assert "Seam check (flow_m3s, eHYD vs NOE) on 1 overlapping days" in out
