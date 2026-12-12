"""India macro series from the BIS and OECD SDMX APIs: parsing, timing on concrete dates, year-on-year, ingest. No network."""
import json

import numpy as np
import pandas as pd
import pytest

from fnolab.data import macro

T = pd.Timestamp


def ser(pairs):
    return pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([T(d) for d, _ in pairs]), dtype=float)


def seen(s, sessions, timing, frequency="daily", stale_days=10):
    out = macro.align_series(s, pd.DatetimeIndex([T(d) for d in sessions]), timing, frequency, stale_days)
    return [None if np.isnan(v) else v for v in out]


# ---------------------------------------------------------------- SDMX CSV

BIS_DAILY = """FREQ,REF_AREA,UNIT_MEASURE,TITLE,TIME_PERIOD,OBS_VALUE,OBS_STATUS
D,IN,368,"Central bank policy rates - India - Daily, End of period",2025-06-05,6,A
D,IN,368,"Central bank policy rates - India - Daily, End of period",2025-06-06,5.5,A
D,IN,368,"Central bank policy rates - India - Daily, End of period",2025-06-07,NaN,M
D,IN,368,"Central bank policy rates - India - Daily, End of period",2025-06-09,5.5,A
"""

BIS_MONTHLY = """FREQ,REF_AREA,UNIT_MEASURE,TIME_PERIOD,OBS_VALUE,OBS_CONF
M,IN,771,2026-08,4.819742,F
M,IN,771,2026-09,5.542703,F
"""

OECD_MONTHLY = """DATAFLOW,REF_AREA,FREQ,MEASURE,UNIT_MEASURE,ACTIVITY,ADJUSTMENT,TRANSFORMATION,TIME_HORIZ,METHODOLOGY,TIME_PERIOD,OBS_VALUE,OBS_STATUS,UNIT_MULT,DECIMALS,BASE_PER
OECD.SDD.STES:DSD_STES@DF_INDSERV(4.3),IND,M,PRVM,IX,BTE,N,_Z,_Z,N,2026-09,151.0724,A,0,2,2015
OECD.SDD.STES:DSD_STES@DF_INDSERV(4.3),IND,M,PRVM,IX,BTE,N,_Z,_Z,N,2026-08,149.857,A,0,2,2015
OECD.SDD.STES:DSD_STES@DF_INDSERV(4.3),IND,M,PRVM,IX,BTE,N,_Z,_Z,N,2026-07,,A,0,2,2015
"""


def test_parse_sdmx_daily_drops_missing_and_keeps_dates():
    s = macro.parse_sdmx_csv(BIS_DAILY)
    assert list(s.index.strftime("%Y-%m-%d")) == ["2025-06-05", "2025-06-06", "2025-06-09"]
    assert s.tolist() == [6.0, 5.5, 5.5]


def test_parse_sdmx_monthly_dates_the_first_of_the_month_and_sorts():
    s = macro.parse_sdmx_csv(BIS_MONTHLY)
    assert list(s.index) == [T("2026-08-01"), T("2026-09-01")]
    assert s.iloc[-1] == pytest.approx(5.542703)
    o = macro.parse_sdmx_csv(OECD_MONTHLY)  # unsorted, one blank value
    assert list(o.index) == [T("2026-08-01"), T("2026-09-01")] and o.iloc[0] == pytest.approx(149.857)


def test_parse_sdmx_refuses_a_web_page_and_several_series():
    with pytest.raises(ValueError):
        macro.parse_sdmx_csv("<!DOCTYPE html><html>error</html>")
    two = BIS_MONTHLY + "M,IN,628,2026-09,237.07,F\n"
    with pytest.raises(ValueError):
        macro.parse_sdmx_csv(two)


# ---------------------------------------------------------------- timing on concrete dates

def test_repo_change_is_used_from_the_next_day():
    # BIS dates the June 2025 cut (announced Fri 6 Jun 2025) on the 6th: Friday's session still sees 6.0, Monday 5.5.
    s = ser([("2025-06-05", 6.0), ("2025-06-06", 5.5), ("2025-06-09", 5.5)])
    assert seen(s, ["2025-06-05", "2025-06-06", "2025-06-09", "2025-06-19", "2025-06-20"], "india_next_day") == [
        None, 6.0, 5.5, 5.5, None]  # 20 Jun: the last value (9 Jun) is 11 days old -> unknown


def test_repo_dated_on_a_saturday_is_used_on_monday():
    s = ser([("2019-10-04", 5.40), ("2019-10-05", 5.15)])  # BIS dated the 4 Oct 2019 cut on Saturday the 5th
    assert seen(s, ["2019-10-04", "2019-10-07"], "india_next_day") == [None, 5.15]


def test_cpi_september_is_first_used_on_1_november():
    s = ser([("2026-08-01", 4.82), ("2026-09-01", 5.54)])
    assert seen(s, ["2026-10-30", "2026-11-02", "2026-12-31", "2027-01-04"], "monthly_release", "monthly") == [
        4.82, 5.54, 5.54, None]  # 4 Jan: 64 days after 1 Nov with no newer month -> unknown


def test_iip_waits_until_the_first_of_the_third_month():
    s = ser([("2026-08-01", 149.9), ("2026-09-01", 151.1)])
    # MOSPI used to release about the 12th of M+2: August's figure must NOT be seen on 1 Oct, only from 1 Nov
    assert seen(s, ["2026-10-01", "2026-10-30", "2026-11-02", "2026-12-01", "2027-02-02"],
                "monthly_release_late", "monthly") == [None, None, 149.9, 151.1, None]


def test_monthly_release_late_never_earlier_than_monthly_release():
    d = pd.date_range("2015-01-01", "2026-12-01", freq="MS")
    assert (macro.available_dates(d, "monthly_release_late") > macro.available_dates(d, "monthly_release")).all()


# ---------------------------------------------------------------- year on year

def test_yoy_matches_calendar_months_not_positions():
    s = ser([("2024-01-01", 100), ("2024-03-01", 110), ("2025-01-01", 105), ("2025-02-01", 120), ("2025-03-01", 121)])
    y = macro.yoy(s)
    assert y.loc[T("2025-01-01")] == pytest.approx(5.0)
    assert np.isnan(y.loc[T("2025-02-01")])            # Feb 2024 missing: no guess
    assert y.loc[T("2025-03-01")] == pytest.approx(10.0)
    assert y.loc[T("2024-01-01")] != y.loc[T("2024-01-01")]  # NaN: nothing a year earlier


def test_raw_iip_yoy_follows_the_index(monkeypatch):
    t = pd.DataFrame({"key": "in_iip", "d": pd.date_range("2024-01-01", periods=14, freq="MS"),
                      "value": [100.0] * 12 + [103.0, 99.0]})
    monkeypatch.setattr(macro, "_table", lambda: t)
    macro.raw.cache_clear()
    try:
        y = macro.raw("in_iip_yoy")
        assert list(y.index) == [T("2025-01-01"), T("2025-02-01")]
        assert y.tolist() == pytest.approx([3.0, -1.0])
    finally:
        macro.raw.cache_clear()


# ---------------------------------------------------------------- ingest

def test_ingest_one_failing_source_keeps_its_old_rows_and_the_others(monkeypatch, tmp_path):
    monkeypatch.setattr(macro, "out_dir", lambda: tmp_path)
    monkeypatch.setattr(macro.time, "sleep", lambda s: None)
    old = pd.DataFrame({"key": ["in_cpi", "in_repo"], "d": [T("2026-07-01"), T("2026-10-01")], "value": [4.45, 5.5]})
    old.to_parquet(tmp_path / "series.parquet", index=False)

    def fake(meta, session):
        if meta.get("bis") == "WS_LONG_CPI/M.IN.771":
            raise RuntimeError("HTTP 503")
        if meta.get("bis"):
            return ser([("2026-10-19", 5.5)])
        if meta.get("oecd"):
            return ser([("2026-09-01", 151.07)])
        return pd.Series(dtype=float)  # FRED: nothing in this test
    monkeypatch.setattr(macro, "_fetch", fake)
    state = macro.ingest(log=lambda *a: None)
    try:
        assert state["series"]["in_cpi"]["status"].startswith("error") and state["series"]["in_cpi"]["rows"] == 1
        assert state["series"]["in_repo"]["status"] == "ok" and state["series"]["in_repo"]["rows"] == 2
        assert state["series"]["in_iip"]["id"].startswith("oecd:")
        t = pd.read_parquet(tmp_path / "series.parquet")
        assert t[t.key == "in_cpi"]["value"].tolist() == [4.45]
        assert t[t.key == "in_iip"]["value"].tolist() == [151.07]
        assert json.loads((tmp_path / "state.json").read_text())["series"]["in_repo"]["last"] == "2026-10-19"
    finally:
        macro.clear_cache()
