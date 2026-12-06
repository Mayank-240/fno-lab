"""Sparkline endpoint: validation, shape, and split/bonus adjustment (real data only when present)."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from fnolab.analysis import prices
from fnolab.api.app import app

c = TestClient(app)
need = pytest.mark.skipif(not prices.have_eod(), reason="no NSE daily data")
URL = "/api/stocks/sparks"


@need
def test_shape_and_last_value_matches_history():
    r = c.post(URL, json={"symbols": ["RELIANCE", "INFY"], "days": 60})
    assert r.status_code == 200
    out = r.json()
    assert set(out) == {"as_of", "sparks"} and set(out["sparks"]) == {"RELIANCE", "INFY"}
    for sym, vals in out["sparks"].items():
        assert len(vals) == 60 and all(isinstance(v, (int, float)) for v in vals)
        h = prices.history(sym)
        assert vals[-1] == round(float(h["adj_c"].iloc[-1]), 2)
        assert np.allclose(vals, h["adj_c"].iloc[-60:].round(2).to_numpy(), rtol=1e-3)


@need
def test_limits():
    syms = prices.symbols()[:81]
    assert c.post(URL, json={"symbols": syms, "days": 60}).status_code == 422
    assert c.post(URL, json={"symbols": syms[:80], "days": 60}).status_code == 200
    for bad in (19, 251, "60", None):
        assert c.post(URL, json={"symbols": ["RELIANCE"], "days": bad}).status_code == 422, bad


@need
def test_unknown_symbols_are_skipped_not_echoed():
    r = c.post(URL, json={"symbols": ["RELIANCE", "NOSUCHSTOCK", "X'); DROP TABLE t; --"], "days": 20})
    assert r.status_code == 200 and set(r.json()["sparks"]) == {"RELIANCE"}
    assert c.post(URL, json={"symbols": ["NOSUCHSTOCK"]}).json()["sparks"] == {}


@need
def test_split_or_bonus_in_window_leaves_no_cliff():
    # a symbol with a listed split or bonus (half or deeper) inside the last 120 sessions, as applied by prices.history
    by, _, _ = prices._actions()
    live, hit = set(prices.symbols()), None
    for sym in sorted(s for s, g in by.items() if s in live and (g["factor"] <= 0.5).any()):
        h = prices.history(sym)
        if len(h) > 200 and (h["action_factor"].iloc[-119:] <= 0.5).any():
            hit = sym
            break
    if hit is None:
        pytest.skip("no recent split or bonus in the data")
    vals = np.array(c.post(URL, json={"symbols": [hit], "days": 120}).json()["sparks"][hit], dtype=float)
    raw = h["c"].iloc[-120:].to_numpy()
    assert np.nanmin(raw[1:] / raw[:-1]) < 0.6  # the unadjusted series does have the cliff
    assert np.nanmin(vals[1:] / vals[:-1]) > 0.6, hit
    assert vals[-1] == round(float(h["adj_c"].iloc[-1]), 2)
