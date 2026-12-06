"""Market-today tiles on the home page: shape, dates, sparklines; works without the macro module."""
import sys

import pytest
from fastapi.testclient import TestClient

from fnolab.analysis import prices
from fnolab.api.app import app

c = TestClient(app)
need = pytest.mark.skipif(not prices.have_eod(), reason="no NSE daily data")
KEYS = {"key", "label", "group", "value", "unit", "change", "change_unit", "date", "days_old", "spark", "note"}


def _sign(x):
    return (x > 0) - (x < 0)


@need
def test_tiles_shape_dates_and_sparks():
    r = c.get("/api/market/tiles")
    assert r.status_code == 200
    out = r.json()
    assert out["as_of"] and out["tiles"]
    assert {t["group"] for t in out["tiles"]} <= {"India", "World"}
    assert any(t["group"] == "India" for t in out["tiles"])
    for t in out["tiles"]:
        assert KEYS <= set(t), t["key"]
        assert t["date"] and len(t["date"]) == 10, t["key"]
        assert t["days_old"] >= 0
        assert t["change_unit"] in ("%", "bp", "pts")
        assert 1 <= len(t["spark"]) <= 60 and t["spark"][-1] == t["value"], t["key"]
        if t["change"] is not None and len(t["spark"]) >= 2:
            assert _sign(t["change"]) == _sign(t["spark"][-1] - t["spark"][-2]), t["key"]
        if t["days_old"] > 3:
            assert t["note"], t["key"]
    assert len({t["key"] for t in out["tiles"]}) == len(out["tiles"])


@need
def test_tiles_without_macro_module(monkeypatch):
    import fnolab.data

    monkeypatch.setitem(sys.modules, "fnolab.data.macro", None)  # importing it now raises ImportError
    monkeypatch.delattr(fnolab.data, "macro", raising=False)
    r = c.get("/api/market/tiles")
    assert r.status_code == 200
    tiles = r.json()["tiles"]
    assert tiles and all(t["group"] == "India" for t in tiles)


@need
def test_tiles_without_macro_file(monkeypatch, tmp_path):
    from fnolab.data import macro

    monkeypatch.setattr(macro, "series_file", lambda: tmp_path / "missing.parquet")
    macro.clear_cache()
    try:
        r = c.get("/api/market/tiles")
        assert r.status_code == 200
        keys = {t["key"] for t in r.json()["tiles"]}
        assert "nifty" in keys and "sp500" not in keys  # downloaded series are absent, NSE-derived ones remain
    finally:
        monkeypatch.undo()
        macro.clear_cache()


def test_tiles_need_daily_data(monkeypatch):
    monkeypatch.setattr(prices, "have_eod", lambda: False)
    assert c.get("/api/market/tiles").status_code == 409
