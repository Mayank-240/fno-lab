"""The NIFTY quote recorder: fake fetch and fake clock only. Nothing here touches the network."""
import json
import logging
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fnolab.data import quotes
from fnolab.data.quotes import QuoteStore, Recorder, SessionInvalid, TransientError, Universe

DAY = date(2026, 12, 28)  # a Monday
KEY, TOKEN = "fakekey_Qt71x", "faketoken_Rr93Kd0wY"


def instruments() -> pd.DataFrame:
    rows = []
    for exp in ("2026-12-22", "2026-12-29", "2027-01-05", "2027-01-12"):  # the first has expired
        e = date.fromisoformat(exp)
        for k in range(24000, 28001, 50):
            for cp in ("CE", "PE"):
                rows.append({"instrument_token": len(rows), "tradingsymbol": f"NIFTY{e:%y}{e.month}{e:%d}{k}{cp}", "name": "NIFTY",
                             "expiry": exp, "strike": float(k), "tick_size": 0.05, "lot_size": 65, "instrument_type": cp,
                             "segment": "NFO-OPT", "exchange": "NFO", "last_price": 0.0})
    for exp in ("2026-12-29", "2027-01-26"):
        rows.append({"instrument_token": len(rows), "tradingsymbol": f"NIFTY{exp[2:4]}{['DEC', 'JAN'][exp[5:7] == '01']}FUT", "name": "NIFTY",
                     "expiry": exp, "strike": 0.0, "tick_size": 0.1, "lot_size": 65, "instrument_type": "FUT", "segment": "NFO-FUT",
                     "exchange": "NFO", "last_price": 0.0})
    rows.append({"instrument_token": 999, "tradingsymbol": "BANKNIFTY26D2955000CE", "name": "BANKNIFTY", "expiry": "2026-12-29",
                 "strike": 55000.0, "tick_size": 0.05, "lot_size": 30, "instrument_type": "CE", "segment": "NFO-OPT", "exchange": "NFO",
                 "last_price": 0.0})
    return pd.DataFrame(rows)


class FakeClock:
    def __init__(self, t: datetime):
        self.t = t

    def now(self):
        return self.t

    def sleep(self, s):
        assert s >= 0
        self.t += timedelta(seconds=s)


class FakeFetch:
    """Quotes from a spot path; options get bid = intrinsic + 10, ask = bid + 0.5. Records every call."""

    def __init__(self, clock, spot=lambda t: 26012.0, fail=lambda t, n: None, exch_day=None):
        self.clock, self.spot, self.fail, self.exch_day, self.calls = clock, spot, fail, exch_day, []
        self.login_calls = []

    # anything with "login" in its name must never be touched
    def login(self, *a, **k):
        self.login_calls.append("login")

    generate_session = auto_login = login

    def __call__(self, keys):
        self.calls.append((self.clock.now(), list(keys)))
        err = self.fail(self.clock.now(), len(self.calls))
        if err:
            raise err
        s = self.spot(self.clock.now())
        ts = self.clock.now() if self.exch_day is None else datetime.combine(self.exch_day, datetime.min.time()).replace(hour=15, minute=30)
        out = {}
        for k in keys:
            if k == quotes.SPOT_KEY:
                out[k] = {"bid": None, "ask": None, "bid_qty": None, "ask_qty": None, "last": s, "volume": None, "oi": None, "ts": ts}
                continue
            m = re.search(r"(\d{5})(CE|PE)$", k)
            if not m:
                out[k] = {"bid": s + 10, "ask": s + 11, "bid_qty": 75, "ask_qty": 150, "last": s + 10.5, "volume": 1e6, "oi": 1e7, "ts": ts}
                continue
            strike, cp = float(m.group(1)), m.group(2)
            bid = max(strike - s if cp == "PE" else s - strike, 0) + 10
            out[k] = {"bid": bid, "ask": bid + 0.5, "bid_qty": 650, "ask_qty": 325, "last": bid + 0.25, "volume": 1000, "oi": 5000, "ts": ts}
        self.clock.sleep(0.4)
        return out


def make(tmp_path, start, **kw):
    clock = FakeClock(start)
    fetch = FakeFetch(clock, **kw)
    uni = Universe(instruments(), start.date())
    return Recorder(fetch, uni, QuoteStore(tmp_path, start.date()), clock, log=lambda m: None), fetch, clock


def stored(tmp_path) -> pd.DataFrame:
    return quotes.load(tmp_path)[0]


# ---------------------------------------------------------------- universe

def test_universe_two_nearest_live_expiries_21_strikes_each():
    u = Universe(instruments(), DAY)
    assert u.expiries == [date(2026, 12, 29), date(2027, 1, 5)]  # 22 Dec expired, 12 Jan too far
    u.centre(26012.0)
    assert u.centre_strike == 26000.0
    assert len(u.options) == 84
    for e in u.expiries:
        ks = sorted({c.strike for c in u.options if c.expiry == e})
        assert ks == [26000.0 + 50 * i for i in range(-10, 11)]
    keys = u.keys()
    assert keys[0] == "NSE:NIFTY 50" and keys[1] == "NFO:NIFTY26DECFUT" and len(keys) == 86
    assert not any("BANKNIFTY" in k for k in keys)


def test_recentre_only_after_more_than_two_strikes():
    u = Universe(instruments(), DAY)
    u.centre(26000.0)
    assert not u.needs_recentre(26110.0)  # nearest strike 26100: two strikes away
    assert u.needs_recentre(26130.0)      # nearest 26150: three strikes
    assert u.needs_recentre(25860.0)
    u.centre(26130.0)
    assert u.centre_strike == 26150.0 and min(c.strike for c in u.options) == 25650.0


def test_window_stays_21_wide_at_the_edge_of_the_ladder():
    u = Universe(instruments(), DAY)
    u.centre(24010.0)
    assert len(u.options) == 84 and min(c.strike for c in u.options) == 24000.0


def test_recorder_recentres_when_spot_moves(tmp_path):
    rec, fetch, _ = make(tmp_path, datetime(2026, 12, 28, 9, 15), spot=lambda t: 26000.0 if t.minute < 25 else 26300.0)
    rec.run(until=datetime(2026, 12, 28, 9, 27))
    q = stored(tmp_path)
    early = q[(q["ts"] == datetime(2026, 12, 28, 9, 24)) & (q["cp"] == "CE")]["strike"]
    late = q[(q["ts"] == datetime(2026, 12, 28, 9, 26)) & (q["cp"] == "CE")]["strike"]
    assert early.median() == 26000.0 and late.median() == 26300.0


# ---------------------------------------------------------------- cadence

def test_day_slots_and_fast_windows():
    s = quotes.day_slots(DAY)
    assert len(s) == 453 and s[0] == datetime(2026, 12, 28, 9, 15) and s[-1] == datetime(2026, 12, 28, 15, 30)
    st = set(s)
    d = lambda h, m, sec=0: datetime(2026, 12, 28, h, m, sec)  # noqa: E731
    assert all(d(9, 19) + timedelta(seconds=5 * i) in st for i in range(24))           # 09:19:00 .. 09:20:55
    assert all(d(15, 15) + timedelta(seconds=5 * i) in st for i in range(60))          # 15:15:00 .. 15:19:55
    assert d(9, 18, 55) not in st and d(9, 21, 5) not in st and d(15, 20, 5) not in st and d(15, 14, 55) not in st
    gaps = {b: (b - a).seconds for a, b in zip(s, s[1:])}
    assert all(g in (5, 60) for g in gaps.values())
    assert quotes.next_slot(datetime(2026, 12, 28, 9, 20, 56)) == datetime(2026, 12, 28, 9, 21)
    assert quotes.next_slot(datetime(2026, 12, 28, 8, 0)) == datetime(2026, 12, 28, 9, 15)
    assert quotes.next_slot(datetime(2026, 12, 28, 15, 30, 1)) is None


def test_waits_for_open_then_records_on_the_grid(tmp_path):
    rec, fetch, clock = make(tmp_path, datetime(2026, 12, 28, 9, 10))
    assert rec.run(until=datetime(2026, 12, 28, 9, 30)) == 0
    q = stored(tmp_path)
    ts = sorted(q["ts"].unique())
    expected = [s for s in quotes.day_slots(DAY) if s <= datetime(2026, 12, 28, 9, 30)]
    assert [pd.Timestamp(t).to_pydatetime() for t in ts] == expected and len(expected) == 38
    assert (q.groupby("ts").size() == 86).all()
    assert all(t >= datetime(2026, 12, 28, 9, 15) for t, _ in fetch.calls)
    assert list(q.columns[:13]) == ["ts", "underlying", "expiry", "strike", "cp", "bid", "ask", "bid_qty", "ask_qty", "last",
                                    "volume", "oi", "spot"] and "fetched_at" in q.columns


def test_full_day_ends_at_close(tmp_path):
    rec, fetch, clock = make(tmp_path, datetime(2026, 12, 28, 9, 14))
    assert rec.run() == 0
    assert stored(tmp_path)["ts"].nunique() == 453 and clock.t.time() < datetime(2026, 12, 28, 15, 31).time()


@pytest.mark.parametrize("start", [datetime(2026, 12, 26, 10, 0), datetime(2026, 12, 28, 15, 31), datetime(2026, 12, 28, 20, 0)])
def test_outside_market_hours_exits_quietly_without_reading_credentials(tmp_path, start):
    class Untouchable:
        def __getattr__(self, name):
            raise AssertionError(f"{name} used outside market hours")

    assert quotes.record(source=Untouchable(), clock=FakeClock(start), root=tmp_path, log=lambda m: None) == 0
    assert not any(tmp_path.iterdir())


def test_holiday_detected_from_stale_index_quote(tmp_path):
    rec, fetch, _ = make(tmp_path, datetime(2026, 12, 28, 9, 14), exch_day=date(2026, 12, 24))
    assert rec.run() == 0
    assert not list(tmp_path.rglob("*.parquet"))
    assert len(fetch.calls) < 10


# ---------------------------------------------------------------- storage and resume

def test_atomic_parts_and_resume_without_duplicates(tmp_path):
    rec, _, _ = make(tmp_path, datetime(2026, 12, 28, 9, 14))
    rec.run(until=datetime(2026, 12, 28, 9, 22))
    first = sorted(tmp_path.rglob("*"))
    assert all(p.name.startswith(("part-", "d=")) for p in first), first  # no temp files left behind
    # a restart a few seconds later carries on in the same day folder
    rec2, fetch2, _ = make(tmp_path, datetime(2026, 12, 28, 9, 22, 30))
    rec2.run(until=datetime(2026, 12, 28, 9, 30))
    q = stored(tmp_path)
    assert not q.duplicated(["ts", "tradingsymbol"]).any()
    assert q["ts"].nunique() == 38
    assert all(p.parent.name == "d=2026-12-28" for p in tmp_path.rglob("part-*.parquet"))
    # starting again over slots already stored fetches nothing new and writes nothing new
    before = sorted(p.name for p in tmp_path.rglob("*.parquet"))
    rec3, fetch3, _ = make(tmp_path, datetime(2026, 12, 28, 9, 25))
    rec3.run(until=datetime(2026, 12, 28, 9, 30))
    assert fetch3.calls == [] and sorted(p.name for p in tmp_path.rglob("*.parquet")) == before


def test_flushes_every_two_minutes_so_a_crash_loses_little(tmp_path):
    clock = FakeClock(datetime(2026, 12, 28, 9, 14))
    fetch = FakeFetch(clock, fail=lambda t, n: KeyboardInterrupt() if t >= datetime(2026, 12, 28, 9, 40) else None)
    store = QuoteStore(tmp_path, DAY)
    store.flush = (lambda orig: (lambda: None if crashed else orig()))(store.flush)  # a hard crash skips the final flush
    crashed = False
    rec = Recorder(fetch, Universe(instruments(), DAY), store, clock, log=lambda m: None)
    try:
        def boom(keys):
            nonlocal crashed
            if clock.now() >= datetime(2026, 12, 28, 9, 40):
                crashed = True
                raise KeyboardInterrupt
            return fetch(keys)
        rec.fetch = boom
        rec.run()
    except KeyboardInterrupt:
        pass
    last = quotes.QuoteStore(tmp_path, DAY).last_slot()
    assert datetime(2026, 12, 28, 9, 37) <= last < datetime(2026, 12, 28, 9, 40)


def test_late_start_writes_a_gap_marker(tmp_path):
    rec, _, _ = make(tmp_path, datetime(2026, 12, 28, 10, 0, 10))
    rec.run(until=datetime(2026, 12, 28, 10, 5))
    gaps = quotes.load(tmp_path)[1]
    assert len(gaps) == 1 and gaps.iloc[0]["ts"] == datetime(2026, 12, 28, 9, 15) and gaps.iloc[0]["end"] == datetime(2026, 12, 28, 10, 0)
    assert gaps.iloc[0]["n_slots"] == len([s for s in quotes.day_slots(DAY) if s <= datetime(2026, 12, 28, 10, 0)])


# ---------------------------------------------------------------- failures

def test_transient_errors_retry_then_gap_marker_and_carry_on(tmp_path):
    bad = datetime(2026, 12, 28, 9, 17)
    rec, fetch, _ = make(tmp_path, datetime(2026, 12, 28, 9, 14),
                         fail=lambda t, n: TransientError("could not reach Kite (ConnectionError)") if bad <= t < bad + timedelta(seconds=60) else None)
    assert rec.run(until=datetime(2026, 12, 28, 9, 25)) == 0
    q, g = quotes.load(tmp_path)
    assert bad not in set(q["ts"]) and datetime(2026, 12, 28, 9, 18) in set(q["ts"])
    assert len(g) == 1 and g.iloc[0]["ts"] == bad and g.iloc[0]["n_slots"] == 1 and "after retries" in g.iloc[0]["reason"]
    retries = [t for t, _ in fetch.calls if bad <= t < bad + timedelta(seconds=60)]
    assert 3 <= len(retries) <= 7  # backed off 1, 2, 4, ... seconds within the minute


def test_one_retry_recovers_without_a_gap(tmp_path):
    rec, fetch, _ = make(tmp_path, datetime(2026, 12, 28, 9, 14), fail=lambda t, n: TransientError("429") if n == 3 else None)
    rec.run(until=datetime(2026, 12, 28, 9, 18))
    assert quotes.load(tmp_path)[1].empty and stored(tmp_path)["ts"].nunique() == 4


def test_invalid_session_mid_day_stops_with_code_2_and_keeps_data(tmp_path):
    msgs = []
    rec, fetch, _ = make(tmp_path, datetime(2026, 12, 28, 9, 14),
                         fail=lambda t, n: SessionInvalid("x") if t >= datetime(2026, 12, 28, 9, 18) else None)
    rec.log = msgs.append
    assert rec.run() == 2
    assert msgs[-1] == quotes.SESSION_MESSAGE
    assert "the broker session is not valid today; log in with the data service, then start the recorder again" in msgs[-1].lower()
    assert stored(tmp_path)["ts"].nunique() == 3 and fetch.login_calls == []
    assert len([c for c in fetch.calls if c[0] >= datetime(2026, 12, 28, 9, 18)]) == 1  # not retried


# ---------------------------------------------------------------- the Kite adapter, with fake service files

class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload


@pytest.fixture
def service(tmp_path, monkeypatch):
    svc = tmp_path / "svc"
    (svc / "state").mkdir(parents=True)
    (svc / "config.json").write_text(json.dumps({"api_key": KEY, "api_secret": "fakesecret_never_used"}))
    (svc / "state" / "token.json").write_text(json.dumps({"access_token": TOKEN, "login_time": datetime.now().isoformat()}))
    monkeypatch.setenv("FNOLAB_KITE_SERVICE_DIR", str(svc))
    calls = []
    csv = instruments().to_csv(index=False)

    def fake_get(url, headers=None, params=None, timeout=None, **kw):
        calls.append((url, dict(headers or {}), params))
        if url.endswith("/instruments/NFO"):
            return FakeResponse(200, text=csv)
        now = datetime(2026, 12, 28, 9, 15)
        data = {}
        for _, k in params:
            if k == quotes.SPOT_KEY:
                data[k] = {"last_price": 26010.0, "timestamp": now.isoformat(sep=" ")}
            else:
                data[k] = {"last_price": 100.0, "volume": 10, "oi": 20, "timestamp": now.isoformat(sep=" "),
                           "depth": {"buy": [{"price": 99.5, "quantity": 650, "orders": 3}], "sell": [{"price": 0, "quantity": 0, "orders": 0}]
                                     if k.endswith("26200CE") else [{"price": 100.5, "quantity": 325, "orders": 2}]}}
        return FakeResponse(200, {"status": "success", "data": data})

    def forbidden(*a, **k):
        raise AssertionError("only GET may ever be used")

    monkeypatch.setattr(quotes.requests, "get", fake_get)
    for verb in ("post", "put", "delete", "patch", "request"):
        monkeypatch.setattr(quotes.requests, verb, forbidden)
    return svc, calls


def kite(clock):
    return quotes.KiteQuotes(min_interval=0, sleep=clock.sleep, monotonic=lambda: 0.0)


def test_no_secret_reaches_any_file_or_log_line(service, tmp_path, caplog, capsys):
    svc, calls = service
    clock, lines = FakeClock(datetime(2026, 12, 28, 9, 14)), []
    root = tmp_path / "quotes"
    with caplog.at_level(logging.DEBUG):
        code = quotes.record(source=kite(clock), clock=clock, root=root, log=lines.append, until=datetime(2026, 12, 28, 9, 21))
        status = quotes.status_text(root)
        table = quotes.spread_table(root)
    assert code == 0 and calls[0][0].endswith("/instruments/NFO") and len(calls) > 20
    assert all(h["Authorization"] == f"token {KEY}:{TOKEN}" for _, h, _ in calls)  # the token is used, only in the header
    written = [p for p in root.rglob("*") if p.is_file()]
    assert any(p.name.startswith("part-") for p in written)
    text = "\n".join(lines) + caplog.text + capsys.readouterr().out + status + table.to_string()
    for secret in (KEY, TOKEN, "fakesecret_never_used"):
        assert secret not in text
        for p in written:
            assert secret.encode() not in p.read_bytes(), p
    q = stored(root)
    row = q[q["tradingsymbol"].str.endswith("26200CE")]
    assert row.empty or row["ask"].isna().all()  # an empty side is stored as missing, not 0
    assert q.loc[q["cp"] == "SPOT", "bid"].isna().all()


def test_rejected_session_exits_2_after_one_request_and_never_logs_in(service, tmp_path, monkeypatch):
    svc, calls = service
    monkeypatch.setattr(quotes.requests, "get", lambda url, **kw: (calls.append((url, kw.get("headers"), None)), FakeResponse(403, {}))[1])
    lines, clock = [], FakeClock(datetime(2026, 12, 28, 9, 12))
    assert quotes.record(source=kite(clock), clock=clock, root=tmp_path / "q", log=lines.append) == 2
    assert len(calls) == 1 and lines[-1] == quotes.SESSION_MESSAGE


def test_missing_or_stale_session_exits_2_without_any_request(service, tmp_path):
    svc, calls = service
    (svc / "state" / "token.json").write_text(json.dumps({"access_token": TOKEN, "login_time": "2026-10-21T08:00:00"}))
    clock = FakeClock(datetime(2026, 12, 28, 9, 12))
    assert quotes.record(source=kite(clock), clock=clock, root=tmp_path / "q", log=lambda m: None) == 2
    (svc / "state" / "token.json").unlink()
    assert quotes.record(source=kite(clock), clock=clock, root=tmp_path / "q", log=lambda m: None) == 2
    assert calls == []


def test_network_error_is_transient_and_names_no_secret(service, monkeypatch):
    import requests as rq

    def down(*a, **k):
        raise rq.ConnectionError(f"boom {TOKEN}")

    monkeypatch.setattr(quotes.requests, "get", down)
    with pytest.raises(TransientError) as e:
        kite(FakeClock(datetime(2026, 12, 28, 9, 15))).fetch([quotes.SPOT_KEY])
    assert TOKEN not in str(e.value) and e.value.__cause__ is None


def test_adapter_refuses_any_other_path(service):
    with pytest.raises(ValueError):
        kite(FakeClock(datetime(2026, 12, 28, 9, 15)))._get("/orders")


def test_source_has_no_write_or_login_capability():
    src = Path(quotes.__file__).read_text()
    assert set(re.findall(r'"(/[a-zA-Z_/]+)"', src)) == {"/quote", "/instruments/NFO"}
    for word in ("requests.post", "requests.put", "requests.delete", "requests.patch", "requests.request", "session/token",
                 "/orders", "/gtt", "autologin", "auto_login", "import marketdata", "from marketdata", "subprocess", "api_secret",
                 "generate_session", "set_access_token", "os.system", "Keychain"):
        assert word not in src, word
    assert src.count("requests.get(") == 1
    assert "login(" not in src


# ---------------------------------------------------------------- calibration output

def test_spread_table_maths():
    t0, t1 = datetime(2026, 12, 28, 9, 20), datetime(2026, 12, 28, 15, 15)
    near, nxt = pd.Timestamp("2026-12-29"), pd.Timestamp("2027-01-05")
    rows = [
        # ts, expiry, strike, cp, bid, ask, spot
        (t0, near, 26000, "CE", 100.0, 100.5, 26010),  # ATM: 0.50 = 10 ticks, 0.4988 % of mid
        (t0, near, 26000, "PE", 90.0, 90.1, 26010),    # ATM: 0.10 = 2 ticks
        (t0, near, 26100, "CE", 50.0, 50.2, 26010),    # 2 strikes OTM
        (t0, near, 25900, "CE", 150.0, 151.0, 26010),  # 2 strikes ITM
        (t0, near, 26400, "CE", 0.0, 3.0, 26010),      # no bid: excluded
        (t0, near, 26450, "CE", 5.0, 4.0, 26010),      # crossed: excluded
        (t0, nxt, 26000, "CE", 140.0, 141.0, 26010),
        (t0, nxt, 26050, "CE", 120.0, 120.5, 26010),
        (t0 + timedelta(seconds=5), near, 26000, "CE", 1.0, 9.0, 26010),  # not a calibration time
        (t1, near, 26000, "CE", 80.0, 80.3, 26010),
        (t1, near, 26050, "CE", 60.0, 60.1, 26010),
    ]
    q = pd.DataFrame(rows, columns=["ts", "expiry", "strike", "cp", "bid", "ask", "spot"]).assign(tick_size=0.05)
    t = quotes.spread_table(quotes=q)
    atm = t[(t["time"] == "09:20") & (t["expiry_rank"] == "near") & (t["moneyness"] == "ATM")].iloc[0]
    assert atm["n"] == 2 and atm["median_spread_rs"] == pytest.approx(0.30)
    assert atm["median_spread_ticks"] == pytest.approx(6.0)
    assert atm["median_spread_pct_mid"] == pytest.approx((0.5 / 100.25 + 0.1 / 90.05) / 2 * 100)
    allnear = t[(t["time"] == "09:20") & (t["expiry_rank"] == "near") & (t["moneyness"] == "all")].iloc[0]
    assert allnear["n"] == 4 and allnear["n_excluded"] == 2 and allnear["median_spread_rs"] == pytest.approx(0.35)
    assert set(t.loc[(t["time"] == "09:20") & (t["expiry_rank"] == "near"), "moneyness"]) == {"ATM", "OTM 1-2", "ITM 1-2", "OTM 6+", "all"}
    assert t.loc[(t["moneyness"] == "OTM 1-2") & (t["expiry_rank"] == "near") & (t["time"] == "09:20"), "median_spread_ticks"].item() == pytest.approx(4.0)
    nx = t[(t["time"] == "09:20") & (t["expiry_rank"] == "next") & (t["moneyness"] == "all")].iloc[0]
    assert nx["n"] == 2 and nx["median_spread_rs"] == pytest.approx(0.75)
    late = t[(t["time"] == "15:15") & (t["moneyness"] == "all")].iloc[0]
    assert late["n"] == 2 and late["median_spread_rs"] == pytest.approx(0.2)
    assert set(t["time"]) == {"09:20", "15:15"}


def test_status_reports_days_gaps_and_spreads(tmp_path):
    bad = datetime(2026, 12, 28, 9, 30)
    rec, _, _ = make(tmp_path, datetime(2026, 12, 28, 9, 14), fail=lambda t, n: TransientError("down") if bad <= t < bad + timedelta(seconds=60) else None)
    rec.run(until=datetime(2026, 12, 28, 15, 30))
    text = quotes.status_text(tmp_path)
    assert "2026-12-28  452/453 snapshots, 84 options each" in text
    assert "missing: 09:30:00" in text and "gap marker 09:30:00-09:30:00 (1)" in text
    assert "09:20" in text and "15:15" in text and "% of mid" in text
    t = quotes.spread_table(tmp_path)
    atm = t[(t["time"] == "09:20") & (t["expiry_rank"] == "near") & (t["moneyness"] == "ATM")].iloc[0]
    assert atm["median_spread_ticks"] == pytest.approx(10.0)  # the fake quotes are 0.50 wide


def test_status_with_nothing_recorded(tmp_path):
    assert "No quotes recorded yet" in quotes.status_text(tmp_path)
    assert quotes.spread_table(tmp_path).empty


def test_schedule_is_printed_not_installed():
    txt = quotes.schedule_text("/proj")
    assert txt.count("<key>Weekday</key>") == 5 and "<integer>9</integer><key>Minute</key><integer>10</integer>" in txt
    assert "<string>quotes</string><string>record</string>" in txt and "Nothing has been installed" in txt
    assert "06:00" in txt and "NEVER log in" in txt and "launchctl bootstrap" in txt
    plist = txt.split("</plist>")[0] + "</plist>"
    import plistlib

    d = plistlib.loads(plist.encode())
    assert d["Label"] == "com.fnolab.quotes" and d["RunAtLoad"] is True and "KeepAlive" not in d


@pytest.mark.parametrize("start", [datetime(2026, 12, 28, 5, 0), datetime(2026, 12, 28, 8, 0), datetime(2026, 12, 28, 8, 59)])
def test_too_early_on_a_weekday_exits_without_reading_credentials(tmp_path, start):
    class Untouchable:
        def __getattr__(self, name):
            raise AssertionError(f"{name} used before 09:00")

    assert quotes.record(source=Untouchable(), clock=FakeClock(start), root=tmp_path, log=lambda m: None) == 0


def test_long_outage_gap_markers_are_flushed_before_a_crash(tmp_path):
    clock = FakeClock(datetime(2026, 12, 28, 9, 14))
    down = lambda t: datetime(2026, 12, 28, 9, 30) <= t  # noqa: E731
    fetch = FakeFetch(clock, fail=lambda t, n: TransientError("down") if down(t) else None)
    store = QuoteStore(tmp_path, DAY)
    crashed = []
    orig = store.flush
    store.flush = lambda: None if crashed else orig()

    def crash_at_940(seconds):
        clock.t += timedelta(seconds=seconds)
        if clock.t >= datetime(2026, 12, 28, 9, 40):
            crashed.append(1)
            raise KeyboardInterrupt

    clock.sleep = crash_at_940
    with pytest.raises(KeyboardInterrupt):
        Recorder(fetch, Universe(instruments(), DAY), store, clock, log=lambda m: None).run()
    q, g = quotes.load(tmp_path)
    assert q["ts"].max() == datetime(2026, 12, 28, 9, 29)  # rows before the outage are on disk
    assert len(g) >= 5 and g["ts"].min() == datetime(2026, 12, 28, 9, 30)


def test_status_lists_a_day_with_only_gap_markers(tmp_path):
    s = QuoteStore(tmp_path, DAY)
    s.add_gap(datetime(2026, 12, 28, 9, 15), datetime(2026, 12, 28, 9, 20), 30, "network or broker error after retries", datetime(2026, 12, 28, 9, 21))
    s.flush()
    text = quotes.status_text(tmp_path)
    assert "2026-12-28  0/453 snapshots" in text and "gap marker 09:15:00-09:20:00 (30)" in text


def test_cli_record_passes_exit_code_and_allows_one_instance(tmp_path, monkeypatch):
    import fcntl

    monkeypatch.setattr(quotes, "default_root", lambda: tmp_path)
    monkeypatch.setattr(quotes, "record", lambda **kw: 2)
    assert quotes.cli_record() == 2
    monkeypatch.setattr(quotes, "record", lambda **kw: (_ for _ in ()).throw(AssertionError("second instance ran")))
    with open(tmp_path / ".recorder.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert quotes.cli_record() == 0
