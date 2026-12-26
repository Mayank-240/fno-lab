import pytest
from fastapi.testclient import TestClient

from fnolab.api import auth
from fnolab.api.app import app

PW = "correct horse battery"


@pytest.fixture
def locked(monkeypatch):
    auth.set_password(PW)
    auth.reset_attempts()
    yield TestClient(app, follow_redirects=False)
    auth.remove_password()
    auth.reset_attempts()


def test_open_when_no_password():
    c = TestClient(app)
    assert c.get("/api/session").json() == {"login_required": False}
    assert c.get("/api/status").status_code == 200


@pytest.mark.parametrize("header", auth.PROXY_HEADERS)
def test_no_password_refuses_anything_arriving_through_a_proxy(header):
    c = TestClient(app, follow_redirects=False)
    for path in ("/", "/api/status", "/api/docs", "/assets/x.js", "/login"):
        assert c.get(path, headers={header: "1.2.3.4"}).status_code == 403, (header, path)


def test_malformed_cookies_are_denied_not_errors(locked):
    for bad in ("\u0663.abc", "12.\u00e9", "1" * 400 + ".x"):
        assert not auth.valid_session(bad)


def test_short_password_refused():
    with pytest.raises(ValueError):
        auth.set_password("short")
    assert not auth.enabled()


def test_password_file_is_private_and_holds_no_password(locked):
    f = auth.auth_file()
    assert f.stat().st_mode & 0o777 == 0o600
    assert PW not in f.read_text()


PATHS = ["/api/status", "/api/docs", "/api/openapi.json", "/api/session", "/api/strategies", "/api/data/refresh",
         "/api/screener", "/api/portfolio/import/kite", "/api/volatility/NIFTY", "/api/participants", "/api/nothing",
         "/api/signals", "/api/signals/stock/RELIANCE", "/api/signals/test", "/api/signals/pooled", "/api/signals/pooled/x", "/api/signals/sensitivity/RELIANCE", "/api/stocks/sparks", "/api/market/tiles",
         "/api/ml/suggestions", "/api/ml/overview", "/api/ml/template/short_straddle", "/api/ml/research"]


@pytest.mark.parametrize("path", PATHS)
def test_api_denied_without_session(locked, path):
    for method in ("get", "post", "delete"):
        r = getattr(locked, method)(path)
        assert r.status_code == 401, (method, path)
        assert r.json() == {"detail": "Sign in to continue."}


@pytest.mark.parametrize("path", ["/", "/backtest", "/assets/index.js", "/index.html", "/favicon.ico"])
def test_pages_and_assets_redirect_to_login(locked, path):
    r = locked.get(path)
    assert r.status_code == 303 and r.headers["location"] == "/login"


def test_login_page_is_self_contained(locked):
    r = locked.get("/login")
    assert r.status_code == 200 and "Password" in r.text
    assert "/assets/" not in r.text and "<script" not in r.text


def test_login_logout_cycle(locked):
    assert locked.post("/login", data={"password": "wrong password here"}).status_code == 401
    r = locked.post("/login", data={"password": PW})
    assert r.status_code == 303 and r.headers["location"] == "/"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "secure" not in cookie
    assert locked.get("/api/status").status_code == 200
    assert locked.get("/api/session").json() == {"login_required": True}
    assert locked.get("/logout").status_code == 303
    assert locked.get("/api/status").status_code == 401


def test_cookie_is_secure_behind_https_tunnel(locked):
    r = locked.post("/login", data={"password": PW}, headers={"x-forwarded-proto": "https"})
    assert "secure" in r.headers["set-cookie"].lower()


def test_forged_expired_and_stale_cookies_rejected(locked, monkeypatch):
    good = auth.new_session()
    exp, sig = good.split(".")
    for bad in ("", "abc", f"{int(exp) + 1}.{sig}", f"{exp}.{'0' * 64}", "9999999999.", f"1.{sig}"):
        locked.cookies.set(auth.COOKIE, bad)
        assert locked.get("/api/status").status_code == 401, bad
    locked.cookies.set(auth.COOKIE, good)
    assert locked.get("/api/status").status_code == 200
    auth.set_password(PW)  # changing the password signs every session out
    assert locked.get("/api/status").status_code == 401
    monkeypatch.setattr(auth.time, "time", lambda: 0)
    old = auth.new_session()
    monkeypatch.undo()
    assert not auth.valid_session(old)


def test_lockout_after_repeated_wrong_passwords(locked):
    for _ in range(auth.FREE_ATTEMPTS - 1):
        assert locked.post("/login", data={"password": "nope nope nope"}).status_code == 401
    assert locked.post("/login", data={"password": "nope nope nope"}).status_code == 429
    assert auth.wait_seconds() > 0
    r = locked.post("/login", data={"password": PW})  # the right password is refused while locked
    assert r.status_code == 429 and "set-cookie" not in r.headers
    auth.reset_attempts()
    assert locked.post("/login", data={"password": PW}).status_code == 303
