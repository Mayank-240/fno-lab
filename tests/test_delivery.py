"""Delivery data (parsing, storage, history) and the delivery signals, with saved sample text and no network."""
import re
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fnolab.analysis import signals
from fnolab.data import delivery

# the real layout: comma-plus-space separated, "-" where delivery is not reported, many series
SAMPLE = """SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER
20MICRONS, EQ, 04-Dec-2026, 176.67, 177.93, 178.99, 174.41, 178.72, 175.71, 176.61, 48014, 84.80, 1362, 20125, 41.91
21STCENMGM, BE, 04-Dec-2026, 47.53, 47.01, 48.00, 47.00, 47.50, 47.43, 47.08, 2297, 1.08, 28, -, -
360ONE, EQ, 04-Dec-2026, 1205.00, 1201.00, 1235.00, 1191.50, 1220.00, 1220.00, 1215.61, 752372, 9145.90, 45472, 397670, 52.86
RELIANCE, EQ, 04-Dec-2026, 1335.70, 1335.50, 1346.70, 1322.60, 1341.60, 1341.60, 1335.65, 16641669, 222274.31, 272449, 9498653, 57.08
RELIANCE, BE, 04-Dec-2026, 1335.70, 1335.50, 1346.70, 1322.60, 1341.60, 1341.60, 1335.65, 1000, 13.35, 4, 1000, 100.00
SOMESME, SM, 04-Dec-2026, 50.00, 50.00, 51.00, 49.00, 50.50, 50.50, 50.10, 6000, 3.01, 3, 6000, 100.00
GOLDBEES, EQ, 04-Dec-2026, 60.00, 60.10, 60.50, 59.90, 60.20, 60.20, 60.21, 0, 0.00, 0, -, -
"""


def sample_for(d: date) -> str:
    return SAMPLE.replace("04-Dec-2026", f"{d:%d-%b-%Y}")


def test_parse_real_layout():
    df = delivery.parse(SAMPLE, date(2026, 12, 4))
    assert list(df.columns) == delivery.COLUMNS
    assert sorted(set(df["series"])) == ["BE", "EQ"]                   # SM (and any other series) dropped
    assert "21STCENMGM" not in set(df["symbol"]) and "GOLDBEES" not in set(df["symbol"])   # "-" rows dropped, not zero
    r = df[(df["symbol"] == "RELIANCE") & (df["series"] == "EQ")].iloc[0]
    assert r["traded_qty"] == 16641669 and r["deliv_qty"] == 9498653 and r["deliv_pct"] == pytest.approx(57.08)
    assert r["d"] == pd.Timestamp("2026-12-04")
    assert len(df) == 4


def test_parse_refuses_a_file_for_another_day():
    with pytest.raises(ValueError):
        delivery.parse(SAMPLE, date(2026, 12, 3))


MTO = """Security Wise Delivery Position - Compulsory Rolling Settlement
10,MTO,04112021,300306690,0001854
Trade Date <04-NOV-2021>,Settlement Type <N>
Record Type,Sr No,Name of Security,Quantity Traded,Deliverable Quantity(gross across client level),% of Deliverable Quantity to Traded Quantity
20,1,20MICRONS,EQ,33522,25797,76.96
20,1343,RELIANCE,EQ,787160,402932,51.19
20,1400,SOMESME,SM,6000,6000,100.00
"""


def test_parse_mto_layout():
    df = delivery.parse_mto(MTO, date(2021, 11, 4))
    assert list(df.columns) == delivery.COLUMNS and list(df["symbol"]) == ["20MICRONS", "RELIANCE"]
    r = df.iloc[1]
    assert r["traded_qty"] == 787160 and r["deliv_qty"] == 402932 and r["deliv_pct"] == pytest.approx(51.19)
    with pytest.raises(ValueError):
        delivery.parse_mto(MTO, date(2021, 11, 3))


def test_wrong_day_on_the_archive_falls_back_to_the_mto_file(store, monkeypatch):
    calls = []

    class Resp:
        def __init__(self, code, content=b""):
            self.status_code, self.content = code, content

    class Sess:
        def get(self, url, **kw):
            calls.append(url)
            if "MTO_04112021" in url:
                return Resp(200, MTO.encode())
            return Resp(200, sample_for(date(2021, 11, 3)).encode())   # yesterday's file under today's name

    monkeypatch.setattr(delivery.time, "sleep", lambda s: None)
    assert delivery._fetch(date(2021, 11, 4), Sess()) == (date(2021, 11, 4), "new")
    assert len(calls) == 2 and "MTO_04112021.DAT" in calls[1]
    assert delivery._fetch(date(2021, 11, 4), Sess())[1] == "have"
    delivery.compact(log=lambda m: None)
    h = delivery.history("RELIANCE")
    assert list(h["d"]) == [pd.Timestamp("2021-11-04")] and h["deliv_qty"].iloc[0] == 402932


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(delivery, "raw_dir", lambda: tmp_path / "raw")
    monkeypatch.setattr(delivery, "out_dir", lambda: tmp_path / "out")
    delivery.history.cache_clear()
    yield tmp_path
    delivery.history.cache_clear()


def test_history_sums_series_and_leaves_missing_days_out(store):
    (store / "out").mkdir()
    rows = [  # 2nd: EQ and BE on the same day; 3rd: nothing at all; 4th: another stock only
        ("2025-01-01", "ABC", "EQ", 1000, 400, 40.0),
        ("2025-01-02", "ABC", "EQ", 1000, 300, 30.0),
        ("2025-01-02", "ABC", "BE", 500, 500, 100.0),
        ("2025-01-06", "ABC", "EQ", 2000, 1000, 50.0),
        ("2025-01-03", "XYZ", "EQ", 10, 1, 10.0),
    ]
    df = pd.DataFrame(rows, columns=delivery.COLUMNS)
    df["d"] = pd.to_datetime(df["d"])
    df.to_parquet(store / "out" / "2025.parquet", index=False)
    h = delivery.history("ABC")
    assert list(h.columns) == ["d", "deliv_qty", "deliv_pct"]
    assert list(h["d"]) == [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-06")]
    assert list(h["deliv_qty"]) == [400, 800, 1000]
    assert h["deliv_pct"].iloc[1] == pytest.approx(800 / 1500 * 100)   # recomputed from the sums, not averaged
    assert delivery.history("NOPE").empty


def test_history_without_any_data_is_empty(store):
    h = delivery.history("ABC")
    assert h.empty and list(h.columns) == ["d", "deliv_qty", "deliv_pct"]


def test_ingest_stores_by_year_skips_known_gaps_and_does_not_refetch(store, monkeypatch):
    calls, mto_calls = [], []

    class Resp:
        def __init__(self, code, content=b""):
            self.status_code, self.content = code, content

    class Sess:
        def __enter__(self): return self
        def __exit__(self, *a): return False

        def get(self, url, **kw):
            if url == "https://nsearchives.nseindia.com/archives/equities/mto/MTO_02012026.DAT":
                mto_calls.append(url)   # a day with no full file is checked once against the older MTO file
                return Resp(404)
            calls.append(url)
            assert url.startswith("https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_")
            ddmmyyyy = re.search(r"_(\d{8})\.csv$", url).group(1)
            if ddmmyyyy == "02012026":
                return Resp(404)
            d = date(int(ddmmyyyy[4:]), int(ddmmyyyy[2:4]), int(ddmmyyyy[:2]))
            return Resp(200, sample_for(d).encode())

    monkeypatch.setattr(delivery.requests, "Session", Sess)
    monkeypatch.setattr(delivery.time, "sleep", lambda s: None)
    days = [date(2025, 12, 31), date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 5), date(2026, 3, 2)]
    c = delivery.ingest(log=lambda m: None, days=days)
    assert c["new"] == 4 and c["none"] == 1 and len(calls) == 5
    assert len(mto_calls) == 1
    assert sorted(p.name for p in (store / "out").glob("*.parquet")) == ["2025.parquet", "2026.parquet"]
    assert len(pd.read_parquet(store / "out" / "2026.parquet")) == 3 * 4
    h = delivery.history("RELIANCE")
    assert len(h) == 4 and pd.Timestamp("2026-01-02") not in set(h["d"])   # the 404 day is simply absent
    calls.clear()
    c = delivery.ingest(log=lambda m: None, days=days + [date(2026, 3, 3)])
    assert len(calls) == 1 and "03032026" in calls[0]                   # held files and the known gap are not asked for again
    calls.clear()
    delivery.ingest(start="2026-03-04", log=lambda m: None, days=days + [date(2026, 3, 3), date(2026, 3, 4)])
    assert len(calls) == 1 and "04032026" in calls[0]                   # nothing before `start`


def test_coverage_counts_against_the_cash_calendar(store, monkeypatch):
    (store / "out").mkdir()
    df = pd.DataFrame([("2025-01-01", "A", "EQ", 1, 1, 100.0), ("2025-01-03", "A", "EQ", 1, 1, 100.0)], columns=delivery.COLUMNS)
    df["d"] = pd.to_datetime(df["d"])
    df.to_parquet(store / "out" / "2025.parquet", index=False)
    monkeypatch.setattr(delivery, "sessions", lambda: [date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3)])
    c = delivery.coverage()
    assert c["first"] == "2025-01-01" and c["last"] == "2025-01-03" and c["days"] == 2
    assert c["missing"] == 1 and c["missing_days"] == ["2025-01-02"]


# ---------------------------------------------------------------- signals on hand-made frames

def fr(n=120, c=None, pct=40.0, qty=1000.0):
    idx = pd.bdate_range("2024-01-01", periods=n, name="d")
    f = pd.DataFrame(index=idx)
    f["c"] = np.full(n, 100.0) if c is None else np.asarray(c, dtype=float)
    f["deliv_pct"] = np.full(n, float(pct))
    f["deliv_qty"] = np.full(n, float(qty))
    return f


def run(key, f, **params):
    sig = signals.REGISTRY[key]
    return pd.Series(sig.fn(f, **signals.clean_params(sig, params)), index=f.index).astype(float)


def test_delivery_signals_are_registered():
    keys = {"high_delivery", "delivery_surge_up", "delivery_surge_down", "rising_delivery_trend", "low_delivery_rally"}
    assert keys <= set(signals.REGISTRY)
    for k in keys:
        s = signals.REGISTRY[k]
        assert s.needs == "delivery" and s.group == "Volume and delivery"
    assert signals.REGISTRY["high_delivery"].expect is None
    assert signals.REGISTRY["low_delivery_rally"].expect == "down"
    assert signals.clean_params(signals.REGISTRY["high_delivery"], {"pts": 12.5}) == {"pts": 12.5, "days": 20}


def test_high_delivery():
    f = fr()
    f.iloc[30, f.columns.get_loc("deliv_pct")] = 55.0    # exactly 15 points above 40
    f.iloc[60, f.columns.get_loc("deliv_pct")] = 54.9
    s = run("high_delivery", f)
    assert s.iloc[:20].isna().all() and s.iloc[20] == 0.0  # needs 20 earlier sessions
    assert s.iloc[30] == 1.0 and s.iloc[60] == 0.0 and s.iloc[90] == 0.0
    # a missing day is unknown, and so is every day whose window contains it
    g = fr()
    g.iloc[30, g.columns.get_loc("deliv_pct")] = np.nan
    t = run("high_delivery", g)
    assert t.iloc[30:51].isna().all() and t.iloc[51] == 0.0 and t.iloc[29] == 0.0


def test_delivery_surges():
    c = np.full(120, 100.0)
    c[30], c[60], c[90], c[100] = 101, 101, 99, 100     # up, up, down, flat (versus 100 the day before)
    c[31], c[61], c[91] = 100, 100, 100
    f = fr(c=c)
    q = f.columns.get_loc("deliv_qty")
    f.iloc[30, q], f.iloc[60, q], f.iloc[90, q], f.iloc[100, q] = 2500, 2499, 3000, 3000
    up, down = run("delivery_surge_up", f), run("delivery_surge_down", f)
    assert up.iloc[:20].isna().all() and down.iloc[:20].isna().all()
    assert up.iloc[30] == 1.0 and down.iloc[30] == 0.0        # 2.5x on an up day
    assert up.iloc[60] == 0.0                                 # just under 2.5x
    assert up.iloc[90] == 0.0 and down.iloc[90] == 1.0        # surge on a down day
    assert up.iloc[100] == 0.0 and down.iloc[100] == 0.0      # surge on an unchanged close
    f.iloc[30, q] = np.nan
    assert np.isnan(run("delivery_surge_up", f).iloc[30])


def test_rising_delivery_trend():
    c = 100 + np.arange(100.0)                                # always above its 50-session average
    f = fr(n=100, c=c)
    p = f.columns.get_loc("deliv_pct")
    f.iloc[95:, p] = 47.0
    s = run("rising_delivery_trend", f)
    assert s.iloc[:59].isna().all() and s.iloc[59] == 0.0
    assert s.iloc[97] == 0.0                                  # 44.2 vs 40.35: 3.85 points
    assert s.iloc[98] == 1.0 and s.iloc[99] == 1.0            # 45.6 vs 40.47: 5.13 points
    g = fr(n=100, c=200 - np.arange(100.0))                   # same delivery, falling price
    g.iloc[95:, p] = 47.0
    assert run("rising_delivery_trend", g).iloc[99] == 0.0


def test_low_delivery_rally():
    c = np.full(100, 100.0)
    c[90:] = 100 + 1.2 * np.arange(1, 11)                     # 112 by day 99, from 100 on day 89
    f = fr(n=100, c=c, pct=50.0)
    f.iloc[90:, f.columns.get_loc("deliv_pct")] = 30.0
    s = run("low_delivery_rally", f)
    assert s.iloc[:69].isna().all() and s.iloc[69] == 0.0     # needs 60 + 10 sessions of delivery
    assert s.iloc[97] == 0.0                                  # up 9.6%
    assert s.iloc[98] == 1.0 and s.iloc[99] == 1.0            # up 10.8% and 12% on lower delivery
    g = fr(n=100, c=c, pct=50.0)                              # same rally, delivery unchanged
    assert run("low_delivery_rally", g).iloc[99] == 0.0


def test_days_before_the_full_file_existed_come_from_the_mto_file(store, monkeypatch):
    calls = []
    mto = ("Security Wise Delivery Position - Compulsory Rolling Settlement\n10,MTO,10072012,1,1\n"
           "Trade Date <10-JUL-2012>,Settlement Type <N>\nRecord Type,Sr No,Name of Security,Quantity Traded,x,y\n"
           "20,1,RELIANCE,EQ,1000,400,40.00\n20,2,TCS,EQ,500,250,50.00\n")

    class Resp:
        def __init__(self, code, content=b""):
            self.status_code, self.content = code, content

    class Sess:
        def __enter__(self): return self
        def __exit__(self, *a): return False

        def get(self, url, **kw):
            calls.append(url)
            assert "/archives/equities/mto/MTO_" in url   # the full file is never asked for this early
            return Resp(200, mto.encode()) if url.endswith("MTO_10072012.DAT") else Resp(404)

    monkeypatch.setattr(delivery.requests, "Session", Sess)
    monkeypatch.setattr(delivery.time, "sleep", lambda s: None)
    c = delivery.ingest(log=lambda m: None, days=[date(2012, 7, 10), date(2012, 7, 11)])
    assert c["new"] == 1 and c["none"] == 1 and len(calls) == 2
    h = delivery.history("RELIANCE")
    assert len(h) == 1 and h["deliv_pct"].iloc[0] == 40.0
    calls.clear()
    delivery.ingest(log=lambda m: None, days=[date(2012, 7, 10), date(2012, 7, 11)])
    assert all("10072012" not in u for u in calls)   # the held day is not asked for again
