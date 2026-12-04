"""Readers against real export layouts. Headers and structure come from actual Kite/Console files;
every value below is invented."""
import io

import pandas as pd
import pytest

from fnolab import config, journal
from fnolab.portfolio import review

have_fo = any((config.EOD_DIR / "fo").glob("*.parquet"))
needs_fo = pytest.mark.skipif(not have_fo, reason="NSE F&O daily data not downloaded")
needs_minute = pytest.mark.skipif(not (config.MINUTE_DIR / "NIFTY_SPOT.parquet").exists(), reason="minute cache not built")


def test_kite_holdings_export_layout():
    # Kite web "Holdings" download: every header quoted, a trailing empty column, no title rows.
    csv = ('"Instrument","Qty.","Avg. cost","LTP","Invested","Cur. val","P&L","Net chg.","Day chg.",""\n'
           '"ABCLTD",10,100.5,120,1005,1200,195,19.4,0.5,\n'
           '"XYZ-BE",1500,12.25,10,18375,15000,-3375,-18.37,-1.2,\n')
    raw = review.read_holdings_file(io.BytesIO(csv.encode()), "holdings.csv")
    m = review.guess_columns(raw)
    assert m == {"symbol": "Instrument", "qty": "Qty.", "avg_price": "Avg. cost"}
    h = review.normalise(raw, m)
    assert list(h["symbol"]) == ["ABCLTD", "XYZ"] and list(h["qty"]) == [10, 1500] and h["avg_price"].iloc[1] == pytest.approx(12.25)


@needs_fo
def test_stock_and_other_index_fo_symbols_parse():
    p = journal.parse_symbol("RELIANCE26DEC1400CE")
    assert p["underlying"] == "RELIANCE" and p["cp"] == "CE" and p["strike"] == 1400 and p["has_minute_data"] is False
    assert str(p["expiry"]) == "2026-12-29"                          # the stock's own monthly expiry from the NSE file
    assert journal.parse_symbol("M&M26DECFUT")["underlying"] == "M&M" and journal.parse_symbol("M&M26DECFUT")["cp"] == "FUT"
    assert journal.parse_symbol("BAJAJ-AUTO26DEC9000PE")["underlying"] == "BAJAJ-AUTO"
    assert journal.parse_symbol("ABCAPITAL26DEC322.5CE")["strike"] == 322.5   # stock strikes are not always whole numbers
    assert journal.parse_symbol("reliance 26 dec 1400 ce")["underlying"] == "RELIANCE"
    assert journal.parse_symbol("RELIANCE") is None and journal.parse_symbol("INFY-EQ") is None and journal.parse_symbol("USDINR26DECFUT") is None


@needs_minute
def test_index_symbols_still_resolve_to_the_right_underlying():
    assert journal.parse_symbol("BANKNIFTY26JANFUT")["underlying"] == "BANKNIFTY"      # not NIFTY with a prefix
    w = journal.parse_symbol("NIFTY2610626200CE")
    assert w["underlying"] == "NIFTY" and str(w["expiry"]) == "2026-01-06" and w["has_minute_data"] is True


@needs_fo
def test_stock_fills_get_pnl_and_charges_but_no_fill_quality():
    rows = pd.DataFrame([
        {"symbol": "RELIANCE26DEC1400CE", "time": "2026-12-01 10:00:00", "side": "SELL", "qty": 500, "price": 20.0},
        {"symbol": "RELIANCE26DEC1400CE", "time": "2026-12-03 14:00:00", "side": "BUY", "qty": 500, "price": 15.0},
        {"symbol": "TCS26DECFUT", "time": "2026-12-01 10:05:00", "side": "BUY", "qty": 175, "price": 2500.0},
        {"symbol": "SOMEEQUITY", "time": "2026-12-01 10:05:00", "side": "BUY", "qty": 1, "price": 100.0},
    ])
    r = journal.analyse(rows)
    s = r["summary"]
    assert s["fills"] == 4 and s["recognised"] == 3 and s["no_minute_data"] == 3 and s["unknown_symbols"] == ["SOMEEQUITY"]
    assert set(r["fills"]["status"]) == {journal.NO_MINUTE} and r["fills"]["adverse"].isna().all()
    assert s["round_trips"] == 1 and s["gross_pnl"] == pytest.approx((20.0 - 15.0) * 500)
    assert 40 < s["costs"] < 120 and s["net_pnl"] == pytest.approx(s["gross_pnl"] - s["costs"])   # two orders' brokerage, STT, exchange, GST
    assert "avg_adverse_pct" not in s                                    # nothing was measured against a bar
    assert any(f["level"] == "info" and "without minute data" in f["headline"] for f in r["findings"])
    assert any("not recognised" in f["headline"] for f in r["findings"])
