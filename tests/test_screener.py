"""Screener: bulk numbers must equal the per-symbol reference calculations."""
import json

import pytest
from fastapi.testclient import TestClient

from fnolab import config
from fnolab.analysis import prices, screener, stock
from fnolab.api.app import app

pytestmark = pytest.mark.skipif(not (prices.have_eod() and stock.have_fo()), reason="NSE daily data not downloaded")
c = TestClient(app)


def _strict(resp):
    assert resp.status_code == 200, resp.text
    return json.loads(resp.text, parse_constant=lambda t: (_ for _ in ()).throw(AssertionError(f"non-JSON token {t}")))


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    """Build into a temp file so the test never replaces the user's table."""
    mp = pytest.MonkeyPatch()
    out = tmp_path_factory.mktemp("screener") / "screener.parquet"
    mp.setattr(screener, "path", lambda: out)
    info = screener.build(log=lambda _m: None)
    yield screener.load()[0], info
    mp.undo()


def test_build_covers_the_market(table):
    df, info = table
    assert info["rows"] == len(df) > 1500 and 150 < info["fo_rows"] < 400
    assert df["symbol"].is_unique and df["close"].notna().all()
    assert list(df.columns) == [col["key"] for col in screener.COLUMNS]
    assert df[~df["fo"]]["atm_iv"].isna().all()
    assert df[df["fo"]]["lot"].notna().all()


@pytest.mark.parametrize("sym", ["RELIANCE", "TCS", "SBIN"])
def test_bulk_matches_per_symbol_reference(table, sym):
    df, _ = table
    row = df[df["symbol"] == sym].iloc[0]
    ref = stock.fo_summary(stock.fo_history(sym))
    for k in ("lot", "atm_iv", "iv_percentile_1y", "pcr", "fut_oi_chg_5d", "fut_px_chg_5d"):
        assert row[k] == pytest.approx(ref[k], rel=1e-6), k
    assert (row["buildup"] if isinstance(row["buildup"], str) else None) == (ref["buildup"].split(" (")[0] if ref["buildup"] else None)
    snap = stock.snapshot(sym)
    assert row["close"] == pytest.approx(snap["close"])
    assert row["ret_1y"] == pytest.approx(snap["returns"]["1 year"], abs=1e-6)
    assert row["ret_1m"] == pytest.approx(snap["returns"]["1 month"], abs=1e-6)
    assert row["vol_1y"] == pytest.approx(snap["vol_1y"], rel=1e-6)
    assert row["beta_1y"] == pytest.approx(snap["beta_1y"], rel=1e-6)
    assert row["from_high_pct"] == pytest.approx((snap["close"] / snap["high_52w"] - 1) * 100, abs=1e-6)
    assert row["turnover_cr"] == pytest.approx(snap["avg_turnover_cr"], rel=1e-6)
    assert bool(row["above_200dma"]) == (snap["close"] >= snap["dma200"])


def test_api_serves_table_and_reports_missing(table, tmp_path, monkeypatch):
    s = _strict(c.get("/api/screener"))
    assert len(s["rows"]) > 1500 and s["as_of"] and s["stale"] is False
    assert [col["key"] for col in s["columns"]][0] == "symbol" and "Financial Services" in s["sectors"]
    rel = next(r for r in s["rows"] if r["symbol"] == "RELIANCE")
    assert rel["fo"] is True and rel["lot"] == 500 and rel["sector"]
    assert any(r["atm_iv"] is None for r in s["rows"])  # NaN became null
    monkeypatch.setattr(screener, "path", lambda: tmp_path / "none.parquet")
    r = c.get("/api/screener")
    assert r.status_code == 409 and "not been built" in r.json()["detail"]
    built = _strict(c.post("/api/screener/build"))
    assert built["rows"] > 1500 and (tmp_path / "none.parquet").exists()
