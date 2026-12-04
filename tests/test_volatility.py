"""Volatility tools on the daily F&O file."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fnolab.analysis import prices, stock, volatility
from fnolab.api.app import app
from fnolab.options import bs

pytestmark = pytest.mark.skipif(not (prices.have_eod() and stock.have_fo()), reason="NSE daily data not downloaded")
c = TestClient(app)


def _strict(resp):
    assert resp.status_code == 200, resp.text
    return json.loads(resp.text, parse_constant=lambda t: (_ for _ in ()).throw(AssertionError(f"non-JSON token {t}")))


def test_symbol_list_puts_indices_first():
    lst = _strict(c.get("/api/volatility"))
    assert lst[0] == {"symbol": "NIFTY", "name": "Nifty 50", "index": True}
    assert any(x["symbol"] == "RELIANCE" and not x["index"] for x in lst)


@pytest.mark.parametrize("sym", ["NIFTY", "RELIANCE"])
def test_payload_shape_and_consistency(sym):
    v = _strict(c.get(f"/api/volatility/{sym.lower()}"))
    assert v["symbol"] == sym and v["history"] and v["expiries"] and v["findings"]
    assert {f["level"] for f in v["findings"]} <= {"risk", "watch", "good", "info"}
    last = v["history"][-1]
    assert last["d"] == v["as_of"] and last["iv"] == pytest.approx(v["summary"]["atm_iv"])
    assert last["spread"] == pytest.approx(last["iv"] - last["rv"])
    # ATM IV here is the same number the stock page shows
    assert v["summary"]["atm_iv"] == pytest.approx(stock.fo_summary(stock.fo_history(sym))["atm_iv"])
    pts = v["smile"]["points"]
    assert len(pts) >= 8 and all(p["iv"] is not None and abs(p["moneyness_pct"]) <= 20 for p in pts)
    assert [p["strike"] for p in pts] == sorted(p["strike"] for p in pts)
    assert all((p["side"] == "PE") == (p["strike"] < v["smile"]["forward"]) for p in pts)  # out-of-the-money side only
    term = v["term"]
    assert len(term) >= 2 and [t["days"] for t in term] == sorted(t["days"] for t in term)
    assert all(3 < t["atm_iv"] < 150 for t in term)
    near = next(t for t in term if t["expiry"] == v["expiry"])
    assert near["atm_iv"] == pytest.approx(v["summary"]["atm_iv"], rel=1e-6)


def test_realised_vol_matches_hand_calculation():
    h, source = volatility.history("NIFTY")
    assert source == "NSE index closes"
    idx = prices.index_history("Nifty 50").set_index("d")["c"]
    d = h["d"].iloc[-1]
    rets = idx.pct_change().loc[:d].iloc[-20:]
    assert h["rv"].iloc[-1] == pytest.approx(rets.std() * np.sqrt(252) * 100)


def test_smile_iv_reprices_the_option():
    on, exps = volatility.expiries("NIFTY")
    e = next(x for x in exps if (x - on).days >= 5)
    sm = volatility.smile("NIFTY", on, e)
    p = sm["points"].iloc[len(sm["points"]) // 3]
    g = volatility._chain("NIFTY", on, e)
    settle = float(g[(g["strike"] == p["strike"]) & (g["cp"] == p["side"])]["settle"].iloc[0])
    T = ((e - on).days + 0.26) / 365
    assert float(bs.price(sm["forward"], p["strike"], T, p["iv"] / 100, p["side"] == "CE")) == pytest.approx(settle, abs=0.02)


def test_event_study_uses_only_prior_and_event_day_and_flags_thin_samples():
    v = _strict(c.get("/api/volatility/NIFTY"))
    ev = v["events"]
    assert "anecdotes" in ev["note"] or "too thin" in ev["note"]
    h = volatility.history("NIFTY")[0].dropna(subset=["iv"]).reset_index(drop=True)
    budget = next(e for e in ev["events"] if e["date"] == "2024-07-23")
    i = h.index[h["d"] == pd.Timestamp(budget["session"])][0]
    assert budget["iv_change"] == pytest.approx(h["iv"].iloc[i] - h["iv"].iloc[i - 1])
    assert budget["move_pct"] == pytest.approx(h["ret"].iloc[i])
    b = next(t for t in ev["by_type"] if t["type"] == "Union Budget")
    assert b["events"] == sum(1 for e in ev["events"] if e["type"] == "Union Budget") and b["enough"] == (b["events"] >= 5)
    marked = [r for r in v["history"] if r["event"]]
    assert marked and all(r["event"] in ("Union Budget", "General election result", "RBI policy") or r["event"] for r in marked)


def test_bad_inputs():
    assert c.get("/api/volatility/NOSUCHCO").status_code == 404
    assert c.get("/api/volatility/NIFTY?expiry=2020-01-01").status_code == 422
    exp = _strict(c.get("/api/volatility/NIFTY"))["expiries"][-1]
    far = _strict(c.get(f"/api/volatility/NIFTY?expiry={exp}"))
    assert far["expiry"] == exp
