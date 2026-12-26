"""Measured slippage from recorded quotes and the strangle's re-read verdict."""
import pandas as pd
import pytest

from fnolab.ml import calibrate

COSTS = {"gross_before_slippage": 294108.76, "charges": 120912.68, "slippage": 46454.51, "breakeven_slippage_pct": 1.857}


def _table(pct, days=12, p90=2.0):
    return pd.DataFrame([{"time": t, "expiry_rank": "near", "moneyness": "OTM 3-5", "n": 100, "median_spread_rs": 0.1,
                          "median_spread_ticks": 2.0, "median_spread_pct_mid": pct, "p90_spread_ticks": p90, "days": days}
                         for t in ("09:20", "15:15")] +
                        [{"time": "09:20", "expiry_rank": "next", "moneyness": "ATM", "n": 9, "median_spread_rs": 9, "median_spread_ticks": 99,
                          "median_spread_pct_mid": 50.0, "p90_spread_ticks": 99, "days": 30}])


def test_no_reading_until_enough_days():
    assert calibrate.reread(calibrate.measure(_table(1.0, days=9)), COSTS)["verdict"] == "no reading yet"
    assert calibrate.reread(calibrate.measure(pd.DataFrame()), COSTS)["verdict"] == "no reading yet"


def test_half_the_spread_is_the_cost_and_the_verdict_follows():
    m = calibrate.measure(_table(1.0))                       # 1% quoted spread: 0.5% per side, the assumed figure
    r = calibrate.reread(m, COSTS)
    assert m["measured_pct"] == pytest.approx(0.5) and r["net_at_measured"] == pytest.approx(r["net_at_assumed"])
    assert r["verdict"] == "survives" and r["net_at_assumed"] == pytest.approx(126741.57, abs=1)
    assert calibrate.reread(calibrate.measure(_table(2.0, p90=6.0)), COSTS)["verdict"] == "marginal"   # 1% per side, 3% under stress
    r = calibrate.reread(calibrate.measure(_table(4.0)), COSTS)                                      # 2% per side: past break-even
    assert r["verdict"] == "fails" and r["net_at_measured"] < 0
    at_be = calibrate.reread(calibrate.measure(_table(2 * COSTS["breakeven_slippage_pct"])), COSTS)
    assert abs(at_be["net_at_measured"]) < 1500              # the linear rescale agrees with the stored break-even
