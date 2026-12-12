"""Daily-bar stock F&O engine: one trade worked out from raw bhavcopy rows, shape, and the API."""
import time

import duckdb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fnolab import config
from fnolab.backtest import eod_engine
from fnolab.backtest.runner import run_spec

pytestmark = pytest.mark.skipif(not eod_engine.have_data(), reason="NSE F&O daily data not downloaded")
SRC = f"read_parquet('{config.EOD_DIR}/fo/*.parquet')"


def _spec(**kw):
    spec = {"name": "RELIANCE strangle", "data": "eod", "underlying": "RELIANCE", "start": "2026-06-01", "end": "2026-07-31",
            "capital": 500000, "slippage_pct": 0, "costs": False, "entry": {"dte": 15}, "exit": {"hold": "dte", "dte": 2},
            "legs": [{"side": "SELL", "type": "CE", "expiry": "monthly", "strike": {"by": "pct_otm", "value": 5}, "lots": 1, "sl_pct": 100},
                     {"side": "SELL", "type": "PE", "expiry": "monthly", "strike": {"by": "pct_otm", "value": 5}, "lots": 1, "sl_pct": 100}]}
    spec.update(kw)
    return spec


def test_known_reliance_trade_june_2026():
    # Raw rows: expiry 30 Jun 2026; 15 sessions earlier is 8 Jun; underlying closed 1263.40.
    # 5% out of the money = 1326.57 -> nearest listed call 1330 (strikes 10 apart), close 12.45, lot 500.
    # Stop at 100% of premium = 24.90, checked on closes: first close at or above it is 26.85 on 16 Jun.
    # The 1200 put (5% below = 1200.23) is bought back two sessions before expiry, 25 Jun.
    r = run_spec(_spec())
    ce = r.trades[(r.trades["type"] == "CE") & (r.trades["group"] == 1)].iloc[0]
    pe = r.trades[(r.trades["type"] == "PE") & (r.trades["group"] == 1)].iloc[0]
    assert (ce["strike"], ce["lot_size"], ce["qty"], ce["lot_source"]) == (1330, 500, 500, "bhavcopy")
    assert str(ce["entry_time"]) == "2026-06-08 15:30:00" and ce["entry_price"] == pytest.approx(12.45)
    assert ce["exit_reason"] == "stop-loss (close)" and str(ce["exit_time"].date()) == "2026-06-16"
    assert ce["exit_price"] == pytest.approx(26.85) and ce["gross_pnl"] == pytest.approx((12.45 - 26.85) * 500)
    closes = duckdb.connect().execute(
        f"""SELECT d::DATE, c FROM {SRC} WHERE symbol = 'RELIANCE' AND expiry = '2026-06-30' AND strike = 1330 AND cp = 'CE'
            AND d > '2026-06-08' AND d < '2026-06-16' ORDER BY d""").fetchall()
    assert closes and all(c < 24.90 for _, c in closes)  # the stop really was first hit on the 16th
    assert pe["strike"] == 1200 and pe["exit_reason"] == "time exit" and str(pe["exit_time"].date()) == "2026-06-25"
    assert r.daily["equity"].iloc[-1] == pytest.approx(r.trades["gross_pnl"].sum())


def test_result_shape_matches_minute_engine_and_carries_the_daily_warning():
    r = run_spec(_spec(costs=True, slippage_pct=0.5))
    assert list(r.trades.columns) == eod_engine.COLUMNS
    assert {"date", "pnl", "equity", "open_positions", "spot_close", "margin"} <= set(r.daily.columns)
    assert any(k.startswith("daily bars only") for k in r.warnings)
    assert (r.trades["costs"] > 0).all() and r.summary["peak_margin_estimate"] > 0 and r.summary["trades"] == 2


def test_hold_to_expiry_settles_at_intrinsic_and_futures_work():
    spec = _spec(exit={"hold": "expiry"}, end="2026-06-30")
    spec["legs"] = [{"side": "BUY", "type": "FUT", "expiry": "monthly", "lots": 1},
                    {"side": "SELL", "type": "CE", "expiry": "monthly", "strike": {"by": "atm", "value": 0}, "lots": 1}]
    r = run_spec(spec)
    spot = r.daily["spot_close"].iloc[-1]
    fut, ce = (r.trades[r.trades["type"] == x].iloc[0] for x in ("FUT", "CE"))
    assert (r.trades["exit_reason"] == "expiry settlement").all()
    assert fut["exit_price"] == pytest.approx(spot) and ce["exit_price"] == pytest.approx(max(spot - ce["strike"], 0))


def test_unknown_strike_rule_is_refused():
    spec = _spec()
    spec["legs"][0]["strike"] = {"by": "delta", "value": 0.2}
    with pytest.raises(ValueError, match="atm"):
        run_spec(spec)


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fnolab.api import jobs
    from fnolab.api.app import app

    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    return TestClient(app)


def test_api_lists_symbols_runs_a_job_and_validates(client):
    names = client.get("/api/eod-underlyings").json()
    rel = next(u for u in names if u["symbol"] == "RELIANCE")
    assert rel["kind"] == "stock" and rel["first"] <= "2024-01-01" and any(u["kind"] == "index" for u in names)
    job = client.post("/api/eod-backtests", json={"spec": _spec(underlying="reliance")}).json()["job_id"]
    t0 = time.time()
    while client.get(f"/api/jobs/{job}").json()["status"] == "running" and time.time() - t0 < 120:
        time.sleep(0.3)
    assert client.get(f"/api/jobs/{job}").json()["status"] == "done"
    res = client.get(f"/api/results/{job}").json()
    assert res["spec"]["data"] == "eod" and res["summary"]["trades"] == 2 and len(res["trades"]) == 4
    assert any("daily bars only" in c["headline"] for c in res["checks"])
    bad = _spec()
    bad["legs"][0]["strike"] = {"by": "premium", "value": 10}
    assert client.post("/api/eod-backtests", json={"spec": bad}).status_code == 422
    assert client.post("/api/eod-backtests", json={"spec": _spec(underlying="NOSUCHCO")}).status_code == 422
    assert client.post("/api/eod-backtests", json={"spec": _spec(legs=[])}).status_code == 422
