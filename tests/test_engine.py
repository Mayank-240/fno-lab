"""Engine checks against values worked out by hand from the raw archive rows."""
from datetime import date

import pytest
import yaml

from fnolab import config
from fnolab.backtest.runner import run_spec, set_path
from fnolab.options import bs
from fnolab.reference import rules

FROZEN = {"trades": 34, "net_pnl": 30249.12203293751}
needs_data = pytest.mark.skipif(not (config.MINUTE_DIR / "NIFTY_SPOT.parquet").exists(), reason="minute cache not built")


def _straddle(start, end, **kw):
    spec = yaml.safe_load((config.STRATEGY_DIR / "short_straddle_0920.yaml").read_text())
    spec.update(start=start, end=end, **kw)
    return spec


@needs_data
def test_known_trade_2026_01_02():
    # Raw rows: spot 09:19 close 26181.65 -> ATM 26200. CE 09:20 open 72.15.
    # Sell at 72.15 * 0.995 = 71.79 -> 71.80. Stop 25% -> 89.75.
    # 09:28/09:29 highs are 89.00 (no hit); 09:30 opens 90.75, through the stop:
    # fill at the open, 90.75 * 1.005 = 91.20.
    r = run_spec(_straddle("2026-01-02", "2026-01-02"))
    ce = r.trades[r.trades["type"] == "CE"].iloc[0]
    assert ce["strike"] == 26200
    assert ce["entry_price"] == pytest.approx(71.80)
    assert str(ce["entry_time"]) == "2026-01-02 09:20:00"
    assert ce["exit_reason"] == "stop-loss"
    assert str(ce["exit_time"]) == "2026-01-02 09:30:00"
    assert ce["exit_price"] == pytest.approx(91.20)
    assert ce["lot_size"] == 65
    assert ce["gross_pnl"] == pytest.approx((71.80 - 91.20) * 65)


@needs_data
def test_no_costs_no_slippage_is_pure_price_difference():
    r = run_spec(_straddle("2026-01-02", "2026-01-02", costs=False, slippage_pct=0))
    assert (r.trades["costs"] == 0).all()
    ce = r.trades[r.trades["type"] == "CE"].iloc[0]
    assert ce["entry_price"] == pytest.approx(72.15)
    assert ce["exit_price"] == pytest.approx(90.75)
    assert r.daily["equity"].iloc[-1] == pytest.approx(r.trades["gross_pnl"].sum())


@needs_data
def test_expiry_settles_at_the_exchange_closing_value():
    # 6 Jan 2026 NIFTY expiry. NSE's F&O file gives 26178.70 as the settlement price of every
    # expiring option, equal to the Nifty 50 official close; the last 1-minute print was 26174.65.
    spec = _straddle("2026-01-06", "2026-01-06", costs=False, slippage_pct=0)
    spec["exit"] = {"hold": "expiry", "time": "15:15", "dte": 0}
    for leg in spec["legs"]:
        leg["sl_pct"] = None
    r = run_spec(spec)
    if rules.final_settlement("NIFTY", date(2026, 1, 6)) is None:
        pytest.skip("daily index file not downloaded")
    got = {t.type: t for t in r.trades.itertuples()}
    assert got["CE"].strike == 26200 and got["PE"].strike == 26200
    assert got["CE"].exit_price == 0.0 and got["PE"].exit_price == pytest.approx(21.30)   # 26200 - 26178.70
    assert all(t.exit_reason == "expiry settlement" for t in got.values()) and not r.warnings


@needs_data
def test_expiry_falls_back_to_last_print_and_says_so(monkeypatch):
    monkeypatch.setattr(rules, "final_settlement", lambda name, d: None)   # as on a day the index file has no row
    spec = _straddle("2019-06-27", "2019-06-27", costs=False, slippage_pct=0)
    spec["exit"] = {"hold": "expiry", "time": "15:15", "dte": 0}
    for leg in spec["legs"]:
        leg["sl_pct"] = None
    r = run_spec(spec)
    spot = r.daily["spot_close"].iloc[-1]
    for t in r.trades.itertuples():
        assert t.exit_price == pytest.approx(max(spot - t.strike, 0) if t.type == "CE" else max(t.strike - spot, 0))
    assert any("last spot print" in k for k in r.warnings)


def test_charges_option_sell_2026():
    # Sell 65 units at 100 on NSE after 1 Apr 2026: value 6500.
    c = rules.trade_charges("NSE", "OPT", -1, 100.0, 65, date(2026, 6, 1))
    assert c["stt"] == pytest.approx(6500 * 0.0015)
    assert c["exchange"] == pytest.approx(6500 * 0.0003503)
    assert c["stamp"] == 0
    assert c["gst"] == pytest.approx((20 + 6500 * 0.0003503 + 6500 * 0.000001) * 0.18)
    b = rules.trade_charges("NSE", "OPT", +1, 100.0, 65, date(2024, 6, 1))
    assert b["stt"] == 0 and b["stamp"] == pytest.approx(6500 * 0.00003)
    assert b["exchange"] == pytest.approx(6500 * 0.000495)  # verified NSE rate from 2024-04-01


def test_implied_vol_round_trip():
    import numpy as np

    K = np.array([24000.0, 25000.0, 26000.0])
    for call in (True, False):
        px = bs.price(25000.0, K, 7 / 365, 0.14, call)
        assert bs.implied_vol(px, 25000.0, K, 7 / 365, call) == pytest.approx(0.14, abs=1e-4)


def test_set_path_wildcard():
    spec = {"legs": [{"sl_pct": 1, "strike": {"value": 0}}, {"sl_pct": 2, "strike": {"value": 0}}], "entry": {"time": "09:20"}}
    set_path(spec, "legs.*.sl_pct", 30)
    set_path(spec, "legs.*.strike.value", 2)
    set_path(spec, "entry.time", "10:00")
    assert [l["sl_pct"] for l in spec["legs"]] == [30, 30]
    assert spec["legs"][1]["strike"]["value"] == 2 and spec["entry"]["time"] == "10:00"


@needs_data
def test_intraday_never_carries_overnight_even_on_special_sessions():
    # 2021-11-04 and 2022-10-24 were evening Muhurat sessions; 2024-05-18 ended at 12:29.
    for a, b in (("2021-11-01", "2021-11-10"), ("2022-10-20", "2022-10-27"), ("2024-05-16", "2024-05-21")):
        t = run_spec(_straddle(a, b)).trades
        assert (t["entry_time"].dt.date == t["exit_time"].dt.date).all()
        assert (t["entry_time"].dt.strftime("%H:%M") == "09:20").all()


@needs_data
def test_sweep_runs_in_parallel():
    from fnolab.backtest.runner import sweep

    df = sweep(_straddle("2026-09-01", "2026-09-30"), {"legs.*.sl_pct": [20, 40], "entry.time": ["09:20", "10:00"]}, workers=4)
    assert len(df) == 4 and {"legs.*.sl_pct", "entry.time", "net_pnl", "trades"} <= set(df.columns)
    assert df["net_pnl"].nunique() > 1


XLSX = __import__("pathlib").Path.home() / "Desktop" / "back test " / "backtest10.xlsx"


@needs_data
@pytest.mark.skipif(not XLSX.exists(), reason="the user's reference spreadsheet is not on this machine")
def test_level_flip_matches_users_spreadsheet():
    """The port of backtest10.py must keep producing the user's own entries (step 80, Q1 2022)."""
    import pandas as pd

    x = pd.read_excel(XLSX, sheet_name="Trade Sheet")
    x["Datetime"] = pd.to_datetime(x["Datetime"])
    x = x[x["Datetime"] < "2022-04-01"]
    spec = yaml.safe_load((config.STRATEGY_DIR / "level_flip_intraday_100.yaml").read_text())
    spec.update(start="2022-01-03", end="2022-03-31", slippage_pct=0, costs=False)
    spec["params"]["step"] = 80
    t = run_spec(spec).trades
    mine = set((t["entry_time"] - pd.Timedelta(minutes=1)).astype(str) + t["strike"].astype(str) + t["type"])
    theirs = set(x["Datetime"].astype(str) + x["StrikePrice"].astype(str) + x["CE/PE"])
    assert len(theirs) == 166 and mine == theirs
    assert t["points"].sum() == pytest.approx(431.7, abs=0.2)


@needs_data
def test_default_straddle_numbers_are_frozen():
    """New engine features are opt-in: this result must not move."""
    r = run_spec(_straddle("2026-09-01", "2026-10-21"))
    assert r.summary["trades"] == FROZEN["trades"]
    assert r.summary["net_pnl"] == pytest.approx(FROZEN["net_pnl"], abs=0.01)
