"""Password login for the web app.

Off until a password is set with `fnolab set-password`. Once set, every request (pages, assets, API, docs)
needs a signed session cookie; only the login page itself is open. Requests from 127.0.0.1 are NOT trusted,
because a tunnel delivers every outside request from loopback.
"""
from __future__ import annotations

import hashlib
import hmac
import html
import json
import os
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response

from fnolab import config

COOKIE = "fnolab_session"
SESSION_SECONDS = 7 * 24 * 3600
MIN_LENGTH = 12
FREE_ATTEMPTS = 5          # wrong passwords allowed before waits begin
MAX_WAIT = 15 * 60
PROXY_HEADERS = ("cf-connecting-ip", "cf-ray", "cf-visitor", "cdn-loop", "x-forwarded-for", "x-forwarded-proto", "x-forwarded-host", "x-real-ip", "forwarded", "via")
_SCRYPT = dict(n=2**15, r=8, p=1, dklen=32, maxmem=2**27)

_lock = threading.Lock()
_failures = 0
_locked_until = 0.0


def auth_file() -> Path:
    return Path(os.environ.get("FNOLAB_AUTH_FILE") or config.DATA_DIR / "auth.json")


def _load() -> dict | None:
    try:
        d = json.loads(auth_file().read_text())
    except (OSError, ValueError):
        return None
    return d if d.get("hash") and d.get("salt") and d.get("secret") else None


def enabled() -> bool:
    return _load() is not None


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)


def set_password(password: str) -> None:
    """Stores a salted hash and a fresh signing secret (so every existing session is signed out)."""
    if len(password) < MIN_LENGTH:
        raise ValueError(f"Use at least {MIN_LENGTH} characters.")
    salt = secrets.token_bytes(16)
    f = auth_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump({"salt": salt.hex(), "hash": _hash(password, salt).hex(), "secret": secrets.token_hex(32)}, fh)
    os.replace(tmp, f)
    os.chmod(f, 0o600)


def remove_password() -> None:
    auth_file().unlink(missing_ok=True)


def wait_seconds() -> int:
    return max(0, int(_locked_until - time.time() + 0.999))


def check_password(password: str) -> bool:
    """True when correct. Wrong guesses are counted for everyone together, so many clients cannot share out guesses."""
    global _failures, _locked_until
    d = _load()
    if d is None:
        return False
    with _lock:
        if time.time() < _locked_until:
            return False
        ok = hmac.compare_digest(_hash(password, bytes.fromhex(d["salt"])), bytes.fromhex(d["hash"]))
        if ok:
            _failures = 0
            return True
        _failures += 1
        if _failures >= FREE_ATTEMPTS:
            _locked_until = time.time() + min(MAX_WAIT, 30 * 2 ** (_failures - FREE_ATTEMPTS))
        return False


def reset_attempts() -> None:
    global _failures, _locked_until
    with _lock:
        _failures, _locked_until = 0, 0.0


def _sign(secret: str, expires: int) -> str:
    return hmac.new(bytes.fromhex(secret), str(expires).encode(), hashlib.sha256).hexdigest()


def new_session() -> str:
    expires = int(time.time()) + SESSION_SECONDS
    return f"{expires}.{_sign(_load()['secret'], expires)}"


def valid_session(token: str | None) -> bool:
    d = _load()
    if d is None or not token or "." not in token:
        return False
    exp, sig = token.split(".", 1)
    if not (exp.isascii() and exp.isdigit()) or int(exp) < time.time():
        return False
    return hmac.compare_digest(sig.encode("utf-8", "replace"), _sign(d["secret"], int(exp)).encode())


def _https(request: Request) -> bool:
    return request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").split(",")[0].strip() == "https"


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex"><title>FnO Lab</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#16191d;--muted:#5b6470;--line:#d5d9df;--accent:#1f5fd6;--bad:#b42318}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--card:#1a1e24;--ink:#e8eaed;--muted:#9aa3ae;--line:#323842;--accent:#6ea0ff;--bad:#ff8a80}}
*{box-sizing:border-box}body{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--ink);
font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;padding:16px}
form{width:100%;max-width:340px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:24px}
h1{font-size:18px;margin:0 0 16px}label{display:block;font-size:13px;color:var(--muted);margin-bottom:6px}
input{width:100%;padding:10px 12px;font:inherit;color:inherit;background:var(--bg);border:1px solid var(--line);border-radius:6px}
button{width:100%;margin-top:16px;padding:10px;font:inherit;font-weight:600;color:#fff;background:var(--accent);border:0;border-radius:6px;cursor:pointer}
@media (prefers-color-scheme:dark){button{color:#0b1220}}
p{margin:12px 0 0;font-size:13px;color:var(--bad)}
</style></head><body>
<form method="post" action="/login"><h1>FnO Lab</h1>
<label for="p">Password</label><input id="p" name="password" type="password" autocomplete="current-password" autofocus required>
<button type="submit">Sign in</button>__MSG__</form></body></html>"""


def _page(message: str = "", status: int = 200) -> HTMLResponse:
    msg = f'<p role="alert">{html.escape(message)}</p>' if message else ""
    return HTMLResponse(_PAGE.replace("__MSG__", msg), status_code=status, headers={"Cache-Control": "no-store"})


async def _login(request: Request) -> Response:
    if request.method == "GET":
        return _page()
    if request.method != "POST":
        return Response(status_code=405)
    body = (await request.body())[:4096].decode("utf-8", "replace")
    password = (parse_qs(body, keep_blank_values=True).get("password") or [""])[0]
    if wait_seconds():
        return _page(f"Too many wrong attempts. Try again in {wait_seconds()} seconds.", 429)
    if not check_password(password):
        wait = wait_seconds()
        return _page(f"Too many wrong attempts. Try again in {wait} seconds." if wait else "Wrong password.", 429 if wait else 401)
    r = RedirectResponse("/", status_code=303)
    r.set_cookie(COOKIE, new_session(), max_age=SESSION_SECONDS, httponly=True, samesite="lax", secure=_https(request), path="/")
    return r


async def middleware(request: Request, call_next):
    """Default deny: with a password set, nothing but the login page is served without a valid session."""
    if not enabled():
        # No password: local use only. Anything that came through a tunnel or proxy is refused, so removing the
        # password while a share is running (or starting a tunnel by hand) cannot leave the app open.
        if any(h in request.headers for h in PROXY_HEADERS):
            return PlainTextResponse("FnO Lab is not shared: no password is set on the Mac running it.", status_code=403)
        return await call_next(request)
    path = request.url.path
    if path == "/login":
        return await _login(request)
    if path == "/logout":
        r = RedirectResponse("/login", status_code=303)
        r.delete_cookie(COOKIE, path="/")
        return r
    if valid_session(request.cookies.get(COOKIE)):
        return await call_next(request)
    if path.startswith("/api/"):
        return JSONResponse({"detail": "Sign in to continue."}, status_code=401)
    return RedirectResponse("/login", status_code=303)
