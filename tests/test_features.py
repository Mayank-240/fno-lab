"""Opt-in engine features: indicators without look-ahead, fills, trailing stops, sizing, margin, rolls."""
from datetime import date

import numpy as np
import pytest
import yaml

from fnolab import config
from fnolab.backtest.runner import run_spec
from fnolab.data.minute import DayData
from fnolab.reference import margin

pytestmark = pytest.mark.skipif(not (config.MINUTE_DIR / "NIFTY_SPOT.parquet").exists(), reason="minute cache not built")
DAY = date(2026, 9, 15)


def _straddle(start, end, **kw):
    spec = yaml.safe_load((config.STRATEGY_DIR / "short_straddle_0920.yaml").read_text())
    spec.update(start=start, end=end, **kw)
    return spec


@pytest.mark.parametrize("name", ["vwap", "sma", "ema", "orb"])
def test_indicator_has_no_lookahead(name):
    """Corrupting every bar after i must not change the indicator at or before i."""
    def calc(d):
        return {"vwap": d.vwap, "sma": lambda: d.sma(20), "ema": lambda: d.ema(20), "orb": lambda: d.opening_range(15)[0]}[name]()

    i = 120
    a = DayData("NIFTY", DAY)
    base = calc(a).copy()
    b = DayData("NIFTY", DAY)
    b.spot = b.spot.copy(); b.spot_h = b.spot_h.copy(); b.spot_l = b.spot_l.copy()
    b.spot[i + 1:] *= 3; b.spot_h[i + 1:] *= 3; b.spot_l[i + 1:] *= 3
    f = b._fut if b.future(DAY) or True else None
    for s in b._fut.values():
        s.c[i + 1:] *= 3; s.h[i + 1:] *= 3; s.l[i + 1:] *= 3; s.v[i + 1:] *= 7
    np.testing.assert_allclose(calc(b)[: i + 1], base[: i + 1], equal_nan=True)
    assert np.isfinite(base[i])


def test_vwap_matches_hand_calculation():
    d = DayData("NIFTY", DAY)
    f = d._fut[d.futures_list()[0]] if d.futures_list() else None
    tp = np.where(np.isfinite(f.h), (f.h + f.l + f.c) / 3, 0)
    assert d.vwap()[30] == pytest.approx((tp[:31] * f.v[:31]).sum() / f.v[:31].sum())


def test_condition_blocks_or_allows_entry():
    always = _straddle("2026-09-01", "2026-09-30")
    always["entry"]["conditions"] = [{"left": "spot", "op": "above", "right": 0}]
    never = _straddle("2026-09-01", "2026-09-30")
    never["entry"]["conditions"] = [{"left": "spot", "op": "below", "right": 0}]
    base = run_spec(_straddle("2026-09-01", "2026-09-30"))
    assert run_spec(always).summary["net_pnl"] == pytest.approx(base.summary["net_pnl"])
    assert len(run_spec(never).trades) == 0
    win = _straddle("2026-09-01", "2026-09-30")
    win["entry"].update(until="11:00", conditions=[{"left": "spot", "op": "above", "right": "vwap"}])
    t = run_spec(win).trades
    assert len(t) and (t["entry_time"].dt.strftime("%H:%M") >= "09:20").all() and (t["entry_time"].dt.strftime("%H:%M") <= "11:00").all()


def test_liquidity_fill_never_better_than_flat_and_floors_at_a_tick():
    cheap = _straddle("2026-09-01", "2026-09-30")
    for leg in cheap["legs"]:
        leg["strike"] = {"by": "premium", "value": 2}  # Rs 2 options: 0.5% is one paisa, below the tick
        leg["sl_pct"] = None
    flat = run_spec(cheap)
    liq = run_spec({**cheap, "fill": {"model": "liquidity", "min_ticks": 1}})
    assert liq.summary["net_pnl"] < flat.summary["net_pnl"]
    a, b = flat.trades.iloc[0], liq.trades.iloc[0]
    assert a["strike"] == b["strike"] and b["entry_price"] <= a["entry_price"] - 0.05 + 1e-9  # sold at least a tick lower


def test_trailing_stop_only_tightens_and_changes_exits():
    spec = _straddle("2026-09-01", "2026-10-21")
    for leg in spec["legs"]:
        leg["trail_pct"] = 25
    t = run_spec(spec).trades
    base = run_spec(_straddle("2026-09-01", "2026-10-21")).trades
    assert (t["exit_reason"] == "stop-loss").sum() >= (base["exit_reason"] == "stop-loss").sum()
    # a trailed short can stop out in profit; a fixed 25% stop never can
    assert (t[t["exit_reason"] == "stop-loss"]["points"] > 0).any()
    assert not (base[base["exit_reason"] == "stop-loss"]["points"] > 0).any()


def test_margin_estimate_ordering():
    spot, T = 25000.0, 7 / 365
    naked = [{"cp": "CE", "strike": 25000, "side": -1, "qty": 65, "price": 180.0, "t_years": T}]
    spread = naked + [{"cp": "CE", "strike": 25200, "side": 1, "qty": 65, "price": 95.0, "t_years": T}]
    fut = [{"cp": "FUT", "strike": 0, "side": 1, "qty": 65, "price": spot, "t_years": T}]
    long_only = [{"cp": "CE", "strike": 25000, "side": 1, "qty": 65, "price": 180.0, "t_years": T}]
    est = lambda legs: margin.estimate(legs, spot)   # no symbol/date: fallback scan ranges (9.3%, 4 vol points)
    assert est(long_only)["total"] == 0 and est(fut)["source"] == "fallback"
    assert est(fut)["scan"] == pytest.approx(spot * 65 * 0.093, rel=1e-6)          # full scan range beats the extreme move
    assert est(fut)["total"] == pytest.approx(spot * 65 * 0.113, rel=1e-6)         # plus 2% exposure
    assert est(spread)["scan"] <= (200 - 85) * 65 + 1                              # a spread cannot lose more than width minus credit
    assert est(spread)["scan"] < 0.2 * est(naked)["scan"]
    assert 0.05 * spot * 65 < est(naked)["scan"] < 0.093 * spot * 65


def test_expiry_day_add_on_is_dated():
    spot, T = 25000.0, 0.2 / 365
    leg = lambda e: [{"cp": "CE", "strike": 25000, "side": -1, "qty": 65, "price": 40.0, "t_years": T, "expiry": e}]
    base = margin.estimate(leg(date(2024, 11, 14)), spot, "index", None, date(2024, 11, 14))["exposure"]
    after = margin.estimate(leg(date(2024, 11, 21)), spot, "index", None, date(2024, 11, 21))["exposure"]
    other = margin.estimate(leg(date(2024, 11, 28)), spot, "index", None, date(2024, 11, 21))["exposure"]
    assert base == pytest.approx(spot * 65 * 0.02) and after == pytest.approx(spot * 65 * 0.04) and other == base


def test_margin_estimate_tracks_exchange_arrays():
    """With the exchange's scan ranges, the repriced scenarios should land near the file's own arrays."""
    from datetime import timedelta

    from fnolab.data import span

    got = span.latest_contracts()
    if got is None:
        pytest.skip("no SPAN file ingested")
    con, _, d = got
    hit = span.params_before("NIFTY", d + timedelta(days=1))
    if hit is None or hit["as_of"] != d:
        pytest.skip("scan ranges for the latest file are not in params.parquet")
    n = con[con["symbol"] == "NIFTY"]
    fut = n[n["kind"] == "FUT"].sort_values("expiry").iloc[0]
    e, spot = fut["expiry"], float(span.scan_params().query("symbol == 'NIFTY'").iloc[-1]["spot"])
    opts = n[(n["kind"] == "OPT") & (n["expiry"] == e)]
    k = float(opts.iloc[(opts["strike"] - spot).abs().argmin()]["strike"])
    T = ((e.date() - d).days + 0.26) / 365
    px = lambda cp: float(opts[(opts["strike"] == k) & (opts["cp"] == cp)]["price"].iloc[0])
    lot = 65
    ex_f = span.exchange_span([{"symbol": "NIFTY", "expiry": e, "strike": 0, "cp": "FUT", "qty": lot}])
    assert ex_f["by_symbol"][0]["scan_risk"] == pytest.approx(lot * max(fut[a] for a in span.A))   # definition of scan risk
    mine_f = margin.estimate([{"cp": "FUT", "strike": 0, "side": 1, "qty": lot, "price": float(fut["price"]), "t_years": T}], spot, "index", "NIFTY", d + timedelta(days=1))
    assert mine_f["source"] == "exchange file" and mine_f["scan"] == pytest.approx(ex_f["by_symbol"][0]["scan_risk"], rel=0.03)
    ex_s = span.exchange_span([{"symbol": "NIFTY", "expiry": e, "strike": k, "cp": cp, "qty": -lot} for cp in ("CE", "PE")])
    mine_s = margin.estimate([{"cp": cp, "strike": k, "side": -1, "qty": lot, "price": px(cp), "t_years": T} for cp in ("CE", "PE")], spot, "index", "NIFTY", d + timedelta(days=1))
    assert mine_s["scan"] == pytest.approx(ex_s["by_symbol"][0]["scan_risk"], rel=0.08)             # short straddle within 8%
    assert ex_s["span"] == pytest.approx(ex_s["by_symbol"][0]["scan_risk"] + lot * (px("CE") + px("PE")))  # premium added back
    assert span.params_before("NIFTY", d) is None or span.params_before("NIFTY", d)["as_of"] < d    # never the same day


def test_margin_is_reported_and_sizing_uses_it():
    r = run_spec(_straddle("2026-09-01", "2026-09-30"))
    assert r.summary["peak_margin_estimate"] > 100000 and "annual_return_pct_of_peak_margin" in r.summary
    big = run_spec(_straddle("2026-09-01", "2026-09-30", capital=1_000_000, sizing={"mode": "margin", "fraction": 0.8}))
    assert big.trades["lots"].min() >= 2 and big.summary["peak_margin_estimate"] <= 1_000_000 * 1.15
    risk = run_spec(_straddle("2026-09-01", "2026-09-30", sizing={"mode": "risk", "rupees": 20000}))
    assert risk.trades["lots"].max() >= 2
    none = run_spec(_straddle("2026-09-01", "2026-09-30", capital=10000, sizing={"mode": "margin", "fraction": 0.8}))
    assert len(none.trades) == 0 and any("zero lots" in k for k in none.warnings)


def test_roll_keeps_a_position_through_expiries():
    spec = _straddle("2026-08-03", "2026-10-21")
    spec["exit"] = {"hold": "roll", "time": "15:00", "dte": 0}
    spec["entry"]["dte"] = None
    for leg in spec["legs"]:
        leg["sl_pct"] = None
    t = run_spec(spec).trades
    rolled = t[t["exit_reason"] == "rolled"]
    assert len(rolled) >= 10 and t["group"].nunique() == 1
    assert (rolled["exit_time"].dt.normalize() == rolled["expiry"]).all()  # closed on its own expiry day
    assert t["expiry"].nunique() >= 6
