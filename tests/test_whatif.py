"""What-if comparison and stress test, through the API, on the real daily data."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fnolab import config
from fnolab.analysis import prices, stock
from fnolab.api.app import app

pytestmark = pytest.mark.skipif(not (prices.have_eod() and stock.have_fo()), reason="NSE daily data not downloaded")
c = TestClient(app)


def _strict(resp):
    assert resp.status_code == 200, resp.text
    return json.loads(resp.text, parse_constant=lambda t: (_ for _ in ()).throw(AssertionError(f"non-JSON token {t}")))


def _holdings():
    df = pd.read_csv(config.ROOT / "tests" / "sample_portfolio.csv")
    return [{"symbol": r["Instrument"], "qty": float(r["Qty."]), "avg_price": float(r["Avg. cost"])} for _, r in df.iterrows()]


def _nifty_put():
    f = c.get("/api/stocks/RELIANCE/fo").json()  # only to learn the current monthly expiry
    return {"symbol": "nifty", "expiry": f["chain_info"]["expiry"], "strike": 25000, "type": "PE", "qty": 650, "avg_price": 150}


def test_stress_is_beta_times_move_and_linear():
    s = _strict(c.post("/api/portfolio/stress", json={"holdings": _holdings()}))
    assert s["unmatched"] == ["NOSUCHCO"] and [x["move_pct"] for x in s["scenarios"]] == [-20, -10, -5, 10]
    by = {x["move_pct"]: x for x in s["scenarios"]}
    want = sum(h["value"] * h["beta"] for h in s["holdings"]) * -0.10
    assert by[-10]["equity_change"] == pytest.approx(want) and by[-10]["fo_change"] == 0
    assert by[-20]["total_change"] == pytest.approx(2 * by[-10]["total_change"])
    assert by[10]["total_change"] == pytest.approx(-by[-10]["total_change"])
    assert -15 < by[-10]["total_pct_of_equity_value"] < -6  # a large-cap mix: beta near 1
    assert any("beta" in n for n in s["notes"])


def test_put_hedge_is_repriced_and_shown_separately():
    s = _strict(c.post("/api/portfolio/stress", json={"holdings": _holdings(), "positions": [_nifty_put()]}))
    by = {x["move_pct"]: x for x in s["scenarios"]}
    assert by[-10]["fo_change"] > 0 > by[-10]["equity_change"] and by[10]["fo_change"] < 0
    # convex: twice the fall more than doubles the put's gain; the loss on a rally is capped at its value
    assert by[-20]["fo_change"] > 2 * by[-10]["fo_change"]
    leg = s["legs"][0]
    assert leg["is_index"] and leg["beta"] == 1 and by[10]["fo_change"] >= -leg["mark"] * 650 - 1e-6
    # deep in the money after a 20% fall the gain approaches intrinsic: (K - F*0.8) - mark, per unit
    assert by[-20]["fo_change"] / 650 > 25000 * 0.15
    assert by[-10]["total_change"] == pytest.approx(by[-10]["equity_change"] + by[-10]["fo_change"])


def test_stock_option_is_shocked_by_beta_and_unknown_legs_are_reported():
    f = c.get("/api/stocks/RELIANCE/fo").json()
    k = f["chain"][len(f["chain"]) // 2]["strike"]
    pos = [{"symbol": "RELIANCE", "expiry": f["chain_info"]["expiry"], "strike": 0, "type": "FUT", "qty": 500, "avg_price": 1300},
           {"symbol": "RELIANCE", "expiry": f["chain_info"]["expiry"], "strike": k, "type": "CE", "qty": -500, "avg_price": 20},
           {"symbol": "RELIANCE", "expiry": f["chain_info"]["expiry"], "strike": 1, "type": "PE", "qty": 1, "avg_price": 1}]
    s = _strict(c.post("/api/portfolio/stress", json={"positions": pos, "moves": [-10]}))
    fut = next(l for l in s["legs"] if l["type"] == "FUT")
    assert not fut["is_index"] and 0.3 < fut["beta"] < 2
    assert fut["changes"]["-10.0"] == pytest.approx(fut["mark"] * -0.10 * fut["beta"] * 500)
    assert len(s["fo_missing"]) == 1 and s["equity_value"] == 0
    assert c.post("/api/portfolio/stress", json={}).status_code == 422
    assert c.post("/api/portfolio/stress", json={"positions": pos, "moves": [-95]}).status_code == 422


def test_whatif_shows_what_changed():
    before = {"holdings": _holdings()}
    trimmed = [h for h in _holdings() if h["symbol"] != "SBIN"]  # SBIN is the 20% position and a bank
    after = {"holdings": trimmed, "positions": [_nifty_put()]}
    w = _strict(c.post("/api/portfolio/whatif", json={"before": before, "after": after}))
    assert w["before"]["headline"]["top_holding"] == "SBIN" and w["after"]["headline"]["top_holding"] != "SBIN"
    assert w["deltas"]["holdings"] == -1 and w["deltas"]["value"] < 0 and w["deltas"]["top_sector_weight"] < 0
    kinds = {x["kind"]: x for x in w["changes"]}
    assert kinds["sector"]["change"] == "level" and kinds["sector"]["before"]["level"] == "risk"  # 54% financials before
    assert kinds["single_stock"]["before"]["headline"] != kinds["single_stock"]["after"]["headline"]
    assert w["after"]["fo_legs"] == 1 and w["before"]["fo_legs"] == 0
    b10 = next(x for x in w["before"]["stress"] if x["move_pct"] == -10)["total_change"]
    a10 = next(x for x in w["after"]["stress"] if x["move_pct"] == -10)["total_change"]
    assert b10 < 0 < a10  # ten lots of puts more than cover a ten-lakh book
    same = _strict(c.post("/api/portfolio/whatif", json={"before": before, "after": before}))
    assert same["changes"] == [] and same["deltas"]["value"] == 0
    assert sum(w["before"]["level_counts"].values()) > 0
