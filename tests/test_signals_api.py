"""Signals API: validation always; real-data checks only when NSE daily data is present."""
import pytest
from fastapi.testclient import TestClient

from fnolab.analysis import prices, signals
from fnolab.api.app import app

c = TestClient(app)
need = pytest.mark.skipif(not prices.have_eod(), reason="no NSE daily data")


@need
def test_catalogue_lists_every_signal_with_bounds():
    r = c.get("/api/signals").json()
    assert {s["key"] for s in r["signals"]} == set(signals.REGISTRY)
    assert all(p["lo"] <= p["default"] <= p["hi"] for s in r["signals"] for p in s["params"])
    assert [u["key"] for u in r["universes"]] == ["nifty50", "fo", "nifty500"] and r["universes"][0]["count"] >= 45


@need
def test_test_endpoint_rejects_bad_input():
    ok = {"symbol": "RELIANCE", "signal": "above_average"}
    assert c.post("/api/signals/test", json={**ok, "signal": "__import__('os')"}).status_code == 404
    assert c.post("/api/signals/test", json={**ok, "symbol": "NOSUCHSTOCK"}).status_code == 404
    for bad in ({"days": 10**9}, {"days": "200"}, {"evil": 1}, {"days": None}):
        assert c.post("/api/signals/test", json={**ok, "params": bad}).status_code == 422, bad
    assert c.post("/api/signals/pooled", json={"universe": "everything", "signal": "above_average"}).status_code == 422
    assert c.get("/api/signals/pooled/..%2F..%2Fx").status_code == 404


@need
def test_single_stock_test_and_today_board():
    r = c.post("/api/signals/test", json={"symbol": "reliance", "signal": "above_average", "params": {"days": 50}})
    assert r.status_code == 200
    out = r.json()
    assert out["params"] == {"days": 50} and [h["horizon"] for h in out["horizons"]] == [5, 20, 60]
    assert len(out["path"]) == 60 and out["events"] and out["events"][0]["d"] <= out["last_day"]
    b = c.get("/api/signals/stock/RELIANCE").json()
    assert {s["key"] for s in b["signals"]} == set(signals.REGISTRY)
    row = next(s for s in b["signals"] if s["key"] == "above_average")
    assert row["available"] and row["on_now"] in (True, False) and row["fires"] > 0


@need
def test_sensitivity_lists_every_factor_with_both_measures():
    r = c.get("/api/signals/sensitivity/INFY")
    if r.status_code == 409:
        pytest.skip("no macro data")
    out = r.json()
    assert out["factors"] and all({"key", "label", "beta", "t", "beta_ex_market", "t_ex_market", "n", "reading"} <= set(f) for f in out["factors"])
    assert c.get("/api/signals/sensitivity/NOSUCH").status_code == 404
