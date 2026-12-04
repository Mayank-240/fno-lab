"""MCX commodities: reference series, strike ladder, charges, sessions, and one hand-checked trade."""
from datetime import date

import pandas as pd
import pytest
import yaml

from fnolab import config
from fnolab.backtest.runner import run_spec
from fnolab.data import minute
from fnolab.reference import mcx, rules

needs_data = pytest.mark.skipif(not (config.MINUTE_DIR / "CRUDEOIL_SPOT.parquet").exists(),
                                reason="MCX cache not built (uv run fnolab cache CRUDEOIL)")


def _straddle(start, end, **kw):
    spec = yaml.safe_load((config.STRATEGY_DIR / "short_straddle_0920.yaml").read_text())
    spec.update(underlying="CRUDEOIL", start=start, end=end, **kw)
    spec["entry"]["time"], spec["exit"]["time"] = "10:00", "22:00"
    return spec


@needs_data
def test_reference_is_the_future_the_nearest_option_settles_into():
    ref = pd.read_parquet(config.MINUTE_DIR / "CRUDEOIL_REFERENCE.parquet").set_index("d")["expiry"]
    # 12 Oct 2026: the nearest option expires on the 15th and devolves into the future expiring on the 19th
    assert ref[pd.Timestamp("2026-10-12")] == pd.Timestamp("2026-10-19")
    # the archive has no bars for that option on 14-15 Oct, but it still settles into the 19 Oct future
    assert ref[pd.Timestamp("2026-10-15")] == pd.Timestamp("2026-10-19")
    # after it expires the next option (17 Nov) applies: the 19 Nov future, not the 19 Oct one
    assert ref[pd.Timestamp("2026-10-16")] == pd.Timestamp("2026-11-19")
    sp = minute.spot_frame("CRUDEOIL")
    assert sp.at[pd.Timestamp("2026-10-12 09:59"), "c"] == 8663.0  # raw bar of the 19 Oct future
    day = sp.loc["2026-10-12"]
    assert len(day) == (day.index[-1] - day.index[0]).total_seconds() / 60 + 1  # no missing minutes


@needs_data
def test_known_crude_trade_2026_10_12():
    # Raw rows: reference future 09:59 close 8663 -> nearest listed strike 8650 (strikes are 50 apart).
    # CE 10:00 open 198.5, PE 10:00 open 181.1. CE stop 25% -> 248.125 -> 248.10.
    # CE 11:46 bar: open 244.2 (below the stop), high 256.9 -> filled at the stop, 248.10.
    # PE time exit at the 22:00 open, 67.2. One lot is 100 barrels.
    r = run_spec(_straddle("2026-10-12", "2026-10-12", costs=False, slippage_pct=0))
    ce, pe = (r.trades[r.trades["type"] == x].iloc[0] for x in ("CE", "PE"))
    assert ce["strike"] == 8650 and str(ce["expiry"].date()) == "2026-10-15"
    assert (ce["lot_size"], ce["qty"], ce["lot_source"]) == (100, 100, "mcx.yaml")
    assert ce["entry_price"] == pytest.approx(198.5) and pe["entry_price"] == pytest.approx(181.1)
    assert ce["exit_reason"] == "stop-loss" and str(ce["exit_time"]) == "2026-10-12 11:46:00"
    assert ce["exit_price"] == pytest.approx(248.10)
    assert pe["exit_reason"] == "time exit" and pe["exit_price"] == pytest.approx(67.2)
    assert ce["points"] == pytest.approx(-49.6) and ce["gross_pnl"] == pytest.approx(-4960.0)
    assert pe["points"] == pytest.approx(113.9) and pe["gross_pnl"] == pytest.approx(11390.0)


@needs_data
def test_strike_offset_counts_listed_strikes():
    spec = _straddle("2026-10-12", "2026-10-12", costs=False, slippage_pct=0)
    for leg in spec["legs"]:
        leg["strike"] = {"by": "atm", "value": 2}
    t = run_spec(spec).trades.set_index("type")["strike"]
    assert t["CE"] == 8750 and t["PE"] == 8550  # two listed strikes out of the money each side


@needs_data
def test_evening_only_session_is_traded_not_skipped():
    # 20 Oct 2026 opened at 17:00 (morning session closed for a holiday).
    spec = _straddle("2026-10-20", "2026-10-20")
    spec["entry"]["time"], spec["exit"]["time"] = "18:00", "22:00"
    r = run_spec(spec)
    assert len(r.trades) == 2 and not any("special session" in k for k in r.warnings)
    assert (r.trades["entry_time"].dt.strftime("%H:%M") == "18:00").all()
    morning = run_spec(_straddle("2026-10-20", "2026-10-20"))  # 10:00 entry is outside that session
    assert len(morning.trades) == 0


def test_charges_and_multipliers():
    sell = mcx.trade_charges("OPT", -1, 100.0, 100, date(2026, 6, 1))  # premium value 10,000
    assert sell["stt"] == pytest.approx(10000 * 0.0005) and sell["exchange"] == pytest.approx(10000 * 0.000418)
    assert sell["stamp"] == 0 and sell["gst"] == pytest.approx((20 + 4.18 + 0.01) * 0.18)
    old = mcx.trade_charges("FUT", +1, 6000.0, 100, date(2024, 6, 1))  # before the Oct 2024 revision
    assert old["stt"] == 0 and old["exchange"] == pytest.approx(600000 * 0.000026) and old["stamp"] == pytest.approx(12.0)
    assert rules.trade_charges("MCX", "FUT", -1, 6000.0, 100, date(2026, 6, 1))["stt"] == pytest.approx(600000 * 0.0001)
    assert {n: rules.lot_size(n, date(2026, 10, 15))[0] for n in ("CRUDEOIL", "NATURALGAS", "GOLD", "GOLD_MINI", "SILVER", "SILVER_MINI")} == \
        {"CRUDEOIL": 100, "NATURALGAS": 1250, "GOLD": 100, "GOLD_MINI": 10, "SILVER": 30, "SILVER_MINI": 5}
    assert sum(rules.exercise_charges(1, 50.0, 100, date(2026, 6, 1), "MCX").values()) == 0


def test_index_underlyings_are_untouched():
    for name in ("NIFTY", "BANKNIFTY", "SENSEX"):
        assert "strike_ladder" not in config.UNDERLYINGS[name] and "reference" not in config.UNDERLYINGS[name]
    assert rules.exercise_charges(1, 50.0, 65, date(2026, 6, 1)) == rules.exercise_charges(1, 50.0, 65, date(2026, 6, 1), "NSE")


@needs_data
def test_journal_recognises_mcx_symbols_it_can_and_rejects_the_rest():
    from fnolab import journal

    p = journal.parse_symbol("CRUDEOIL26OCTFUT")
    assert p["underlying"] == "CRUDEOIL" and p["cp"] == "FUT" and str(p["expiry"]) == "2026-10-19"
    assert journal.parse_symbol("GOLDM26DECFUT") is None  # broker symbol for the mini; not mapped
    assert journal.parse_symbol("NIFTY26DEC25000CE")["underlying"] == "NIFTY"
