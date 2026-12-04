"""The Kite importer is read-only and never leaks credentials. Nothing here touches the network."""
import json
import logging
import re
from datetime import date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fnolab.api.app import app
from fnolab.portfolio import kite_import

KEY, TOKEN = "fakekey_9f3a7c", "faketoken_Zq81Lm0pX"
c = TestClient(app)

HOLDINGS = [
    {"tradingsymbol": "RELIANCE", "exchange": "NSE", "quantity": 100, "t1_quantity": 20, "average_price": 1250.5},
    {"tradingsymbol": "INFY-BE", "exchange": "NSE", "quantity": 5, "t1_quantity": 0, "average_price": 1500},
    {"tradingsymbol": "SOLDOUT", "exchange": "NSE", "quantity": 0, "t1_quantity": 0, "average_price": 10},
    {"tradingsymbol": "BSEONLY", "exchange": "BSE", "quantity": 7, "t1_quantity": 0, "average_price": 99},
]
POSITIONS = {"day": [{"tradingsymbol": "IGNORED26DECFUT", "exchange": "NFO", "quantity": 1, "average_price": 1}], "net": [
    {"tradingsymbol": "NIFTY26DEC25000PE", "exchange": "NFO", "quantity": 130, "average_price": 150.25},
    {"tradingsymbol": "NIFTY26D0825500CE", "exchange": "NFO", "quantity": -65, "average_price": 80},
    {"tradingsymbol": "M&M26DECFUT", "exchange": "NFO", "quantity": -350, "average_price": 3100},
    {"tradingsymbol": "RELIANCE26DEC1400CE", "exchange": "NFO", "quantity": 0, "average_price": 20},
    {"tradingsymbol": "CRUDEOIL26DECFUT", "exchange": "MCX", "quantity": 100, "average_price": 5600},
    {"tradingsymbol": "SENSEX26D1085000CE", "exchange": "BFO", "quantity": 20, "average_price": 300},
    {"tradingsymbol": "USDINR26DECFUT", "exchange": "CDS", "quantity": 1000, "average_price": 89},
    {"tradingsymbol": "TCS", "exchange": "NSE", "quantity": 10, "average_price": 2500},
    {"tradingsymbol": "WHATISTHIS26XYZ", "exchange": "NFO", "quantity": 5, "average_price": 1},
]}
NAMES = ["NIFTY", "BANKNIFTY", "M&M", "RELIANCE"]
EXPIRIES = {("NIFTY", 2026, 12): date(2026, 12, 29), ("M&M", 2026, 12): date(2026, 12, 29), ("RELIANCE", 2026, 12): date(2026, 12, 29)}


class FakeResponse:
    def __init__(self, status, data=None):
        self.status_code, self._data = status, data

    def json(self):
        return {"status": "success", "data": self._data}


@pytest.fixture
def service(tmp_path, monkeypatch):
    """A stand-in marketdata_service folder with fake credentials, and a recorder in place of the network."""
    (tmp_path / "state").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"api_key": KEY, "api_secret": "fakesecret_never_used"}))
    (tmp_path / "state" / "token.json").write_text(json.dumps({"access_token": TOKEN, "login_time": datetime.now().isoformat()}))
    monkeypatch.setenv("FNOLAB_KITE_SERVICE_DIR", str(tmp_path))
    monkeypatch.setattr(kite_import, "_fo_reference", lambda: (NAMES, EXPIRIES))
    calls = []

    def fake_get(url, headers=None, timeout=None, **kw):
        calls.append(("GET", url, dict(headers or {})))
        return FakeResponse(200, HOLDINGS if url.endswith("/holdings") else POSITIONS)

    def forbidden(*a, **kw):
        raise AssertionError("only GET may ever be used")

    monkeypatch.setattr(kite_import.requests, "get", fake_get)
    for verb in ("post", "put", "delete", "patch", "request"):
        monkeypatch.setattr(kite_import.requests, verb, forbidden)
    return tmp_path, calls


def test_only_two_get_endpoints_and_no_credentials_leak(service, caplog):
    _, calls = service
    with caplog.at_level(logging.DEBUG):
        resp = c.post("/api/portfolio/import/kite")
    assert resp.status_code == 200
    assert [(m, u) for m, u, _ in calls] == [("GET", "https://api.kite.trade/portfolio/holdings"),
                                             ("GET", "https://api.kite.trade/portfolio/positions")]
    assert all(h == {"X-Kite-Version": "3", "Authorization": f"token {KEY}:{TOKEN}"} for _, _, h in calls)
    for secret in (KEY, TOKEN, "fakesecret_never_used"):
        assert secret not in resp.text and secret not in caplog.text


def test_mapping_and_skips(service):
    d = c.post("/api/portfolio/import/kite").json()
    assert d["holdings"] == [{"symbol": "RELIANCE", "qty": 120.0, "avg_price": 1250.5}, {"symbol": "INFY", "qty": 5.0, "avg_price": 1500.0}]
    assert d["positions"] == [
        {"symbol": "NIFTY", "expiry": "2026-12-29", "strike": 25000.0, "type": "PE", "qty": 130.0, "avg_price": 150.25},
        {"symbol": "NIFTY", "expiry": "2026-12-08", "strike": 25500.0, "type": "CE", "qty": -65.0, "avg_price": 80.0},
        {"symbol": "M&M", "expiry": "2026-12-29", "strike": 0.0, "type": "FUT", "qty": -350.0, "avg_price": 3100.0}]
    skipped = {s["symbol"]: s["reason"] for s in d["skipped"]}
    assert set(skipped) == {"BSEONLY", "CRUDEOIL26DECFUT", "SENSEX26D1085000CE", "USDINR26DECFUT", "TCS", "WHATISTHIS26XYZ"}
    assert "MCX" in skipped["CRUDEOIL26DECFUT"] and "not recognised" in skipped["WHATISTHIS26XYZ"]
    assert "IGNORED26DECFUT" not in json.dumps(d)  # the intraday 'day' list is not used


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_token_asks_for_login_and_never_retries_or_logs_in(service, monkeypatch, status):
    _, calls = service
    monkeypatch.setattr(kite_import.requests, "get", lambda url, **kw: (calls.append(("GET", url, {})), FakeResponse(status))[1])
    resp = c.post("/api/portfolio/import/kite")
    assert resp.status_code == 409 and "./md login" in resp.json()["detail"]
    assert len(calls) == 1 and KEY not in resp.text and TOKEN not in resp.text


def test_stale_or_missing_token_makes_no_request_at_all(service):
    folder, calls = service
    (folder / "state" / "token.json").write_text(json.dumps({"access_token": TOKEN, "login_time": "2026-10-21T08:00:00"}))
    resp = c.post("/api/portfolio/import/kite")
    assert resp.status_code == 409 and "./md login" in resp.json()["detail"] and calls == []
    (folder / "state" / "token.json").unlink()
    assert c.post("/api/portfolio/import/kite").status_code == 409 and calls == []
    assert TOKEN not in resp.text


def test_token_day_boundary():
    now = datetime(2026, 12, 4, 10, 0)
    assert kite_import._token_is_current("2026-12-04T07:30:00", now)
    assert not kite_import._token_is_current("2026-12-03T22:00:00", now)        # yesterday evening: dead at 06:00
    assert kite_import._token_is_current("2026-12-03T22:00:00", datetime(2026, 12, 4, 5, 0))  # still before 06:00
    assert not kite_import._token_is_current("2026-12-04 05:00:00", now)


def test_get_refuses_any_other_path(service):
    with pytest.raises(ValueError):
        kite_import._get("/orders", {})


def test_source_has_no_write_or_login_capability():
    """Static check: no order, GTT, funds or session endpoint, no non-GET verb, no marketdata_service import."""
    src = (Path(kite_import.__file__)).read_text()
    paths = set(re.findall(r'"(/[a-z_/]+)"', src))
    assert paths == {"/portfolio/holdings", "/portfolio/positions"}
    for word in ("requests.post", "requests.put", "requests.delete", "requests.patch", "requests.request", "session/token",
                 "/orders", "/gtt", "/margins", "funds", "autologin", "import marketdata", "kiteconnect", "api_secret"):
        assert word not in src, word
    assert src.count("requests.get(") == 1
    routes = (Path(kite_import.__file__).parent.parent / "api" / "routes_portfolio.py").read_text()
    assert "requests" not in routes
