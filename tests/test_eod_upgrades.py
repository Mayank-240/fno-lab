"""Daily-engine targets, trailing stops, overall stop/target and move-to-cost, each worked out from raw rows.

RELIANCE, 30 Jun 2026 expiry, entered at the close of 8 Jun (15 sessions before), lot 500, no costs or slippage.
Raw closes (NSE F&O bhavcopy):
    date     1330 CE  1360 CE  1200 PE
    08 Jun    12.45     7.20     9.50   <- entry
    09 Jun    12.45     7.10     6.65
    10 Jun     9.85     5.75     9.45
    11 Jun     9.35     5.40     7.65
    12 Jun    17.25     9.90     3.55
    15 Jun    21.20    12.20     2.50
    16 Jun    26.85    15.30     1.20
"""
import duckdb
import pytest

from fnolab import config
from fnolab.backtest import eod_engine
from fnolab.backtest.runner import run_spec

pytestmark = pytest.mark.skipif(not eod_engine.have_data(), reason="NSE F&O daily data not downloaded")
SRC = f"read_parquet('{config.EOD_DIR}/fo/*.parquet')"


def _leg(cp, pct=5, **kw):
    return {"side": "SELL", "type": cp, "expiry": "monthly", "strike": {"by": "pct_otm", "value": pct}, "lots": 1, **kw}


def _spec(legs, **kw):
    return {"name": "t", "data": "eod", "underlying": "RELIANCE", "start": "2026-06-01", "end": "2026-06-30", "capital": 500000,
            "slippage_pct": 0, "costs": False, "entry": {"dte": 15}, "exit": {"hold": "dte", "dte": 2}, "legs": legs, **kw}


def _row(r, cp, strike=None):
    t = r.trades[r.trades["type"] == cp]
    return (t if strike is None else t[t["strike"] == strike]).iloc[0]


def test_raw_rows_are_what_the_docstring_says():
    got = dict(duckdb.connect().execute(
        f"""SELECT d::DATE::VARCHAR || ' ' || strike::INT || cp, c FROM {SRC} WHERE symbol = 'RELIANCE' AND expiry = '2026-06-30'
            AND d IN ('2026-06-08', '2026-06-12', '2026-06-15') AND ((strike IN (1330, 1360) AND cp = 'CE') OR (strike = 1200 AND cp = 'PE'))""").fetchall())
    assert got["2026-06-08 1330CE"] == 12.45 and got["2026-06-12 1330CE"] == 17.25 and got["2026-06-12 1200PE"] == 3.55
    assert got["2026-06-08 1360CE"] == 7.20 and got["2026-06-15 1360CE"] == 12.20


def test_target_on_close():
    # short put sold at 9.50, target 50% -> 4.75; first close at or below it is 3.55 on 12 Jun
    pe = _row(run_spec(_spec([_leg("PE", target_pct=50)])), "PE")
    assert pe["strike"] == 1200 and pe["exit_reason"] == "target (close)" and str(pe["exit_time"].date()) == "2026-06-12"
    assert pe["exit_price"] == pytest.approx(3.55) and pe["gross_pnl"] == pytest.approx((9.50 - 3.55) * 500)


def test_trailing_stop_tightens_from_the_best_close():
    # short call sold at 12.45, trail 50%. Stop after each close: 9 Jun 18.65, 10 Jun 14.75 (best 9.85), 11 Jun 14.00 (best 9.35).
    # 12 Jun closes 17.25, above 14.00 -> out. A fixed 100% stop (24.90) would have held until 16 Jun.
    ce = _row(run_spec(_spec([_leg("CE", trail_pct=50)])), "CE")
    assert ce["exit_reason"] == "stop-loss (close)" and str(ce["exit_time"].date()) == "2026-06-12"
    assert ce["exit_price"] == pytest.approx(17.25) and ce["gross_pnl"] == pytest.approx((12.45 - 17.25) * 500)
    fixed = _row(run_spec(_spec([_leg("CE", sl_pct=100)])), "CE")
    assert str(fixed["exit_time"].date()) == "2026-06-16"


def test_overall_stop_and_target():
    legs = [_leg("CE"), _leg("PE")]
    # structure P&L by close: 9 Jun +1,425; 10 Jun +1,325; 11 Jun +2,475; 12 Jun +575; 15 Jun -875; 16 Jun -3,050
    stop = run_spec(_spec(legs, overall={"sl_rupees": 2000}))
    assert set(stop.trades["exit_reason"]) == {"overall stop-loss (close)"} and set(stop.trades["exit_time"].dt.date.astype(str)) == {"2026-06-16"}
    assert stop.trades["gross_pnl"].sum() == pytest.approx((12.45 - 26.85) * 500 + (9.50 - 1.20) * 500)   # -3,050
    tgt = run_spec(_spec(legs, overall={"target_rupees": 2000}))
    assert set(tgt.trades["exit_reason"]) == {"overall target (close)"} and set(tgt.trades["exit_time"].dt.date.astype(str)) == {"2026-06-11"}
    assert tgt.trades["gross_pnl"].sum() == pytest.approx((12.45 - 9.35) * 500 + (9.50 - 7.65) * 500)     # +2,475


def test_move_stop_to_cost_applies_from_the_next_close():
    # 1330 call with a 30% stop (16.20) goes out on 12 Jun at 17.25. The 1360 call (sold 7.20, no stop of its own)
    # then gets a stop at 7.20: it is NOT closed on 12 Jun (9.90) but on the next close, 15 Jun at 12.20.
    legs = [_leg("CE", sl_pct=30), _leg("CE", pct=8)]
    r = run_spec(_spec(legs, overall={"move_sl_to_cost": True}))
    first, second = _row(r, "CE", 1330), _row(r, "CE", 1360)
    assert str(first["exit_time"].date()) == "2026-06-12" and first["exit_price"] == pytest.approx(17.25)
    assert second["entry_price"] == pytest.approx(7.20) and second["exit_reason"] == "stop-loss (close)"
    assert str(second["exit_time"].date()) == "2026-06-15" and second["exit_price"] == pytest.approx(12.20)
    without = _row(run_spec(_spec(legs)), "CE", 1360)
    assert without["exit_reason"] == "time exit" and str(without["exit_time"].date()) == "2026-06-25"


def test_defaults_leave_results_unchanged():
    legs = [_leg("CE", sl_pct=100), _leg("PE", sl_pct=100)]
    a = run_spec(_spec(legs))
    b = run_spec(_spec([{**l, "target_pct": None, "trail_pct": None} for l in legs], overall={"sl_rupees": None, "target_rupees": None, "move_sl_to_cost": False}))
    assert a.trades["net_pnl"].tolist() == b.trades["net_pnl"].tolist() and a.trades["exit_reason"].tolist() == b.trades["exit_reason"].tolist()
