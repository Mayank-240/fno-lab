"""Read holdings and positions from Zerodha Kite. READ-ONLY.

This is the one feature of the platform that contacts your broker. It can make
exactly two requests, both GETs, listed in ALLOWED_PATHS. It reuses the api key and
the day's access token that ~/Desktop/marketdata_service already keeps; it never
logs in, never refreshes a token, and never places, changes or cancels anything.
The key and token are read at call time and are never logged, returned or stored.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

BASE = "https://api.kite.trade"
ALLOWED_PATHS = ("/portfolio/holdings", "/portfolio/positions")
LOGIN_HINT = "Run `./md login` in ~/Desktop/marketdata_service, then try again."
MONTHS = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}
WEEKLY_MONTH = {**{str(i): i for i in range(1, 10)}, "O": 10, "N": 11, "D": 12}
INDEX_NAMES = ["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"]


class KiteUnavailable(Exception):
    """Raised with a message that is safe to show: it never contains a key or token."""


def service_dir() -> Path:
    return Path(os.environ.get("FNOLAB_KITE_SERVICE_DIR", "~/Desktop/marketdata_service")).expanduser()


def _token_is_current(login_time: str | None, now: datetime | None = None) -> bool:
    """Kite access tokens die at about 06:00 the next morning."""
    if not login_time:
        return True  # unknown: let Kite decide
    try:
        t = datetime.fromisoformat(str(login_time).replace("Z", "")[:19])
    except ValueError:
        return True
    now = now or datetime.now()
    cutoff = now.replace(hour=6, minute=0, second=0, microsecond=0)
    if now < cutoff:
        cutoff -= timedelta(days=1)
    return t >= cutoff


def _auth_header() -> dict:
    d = service_dir()
    try:
        key = json.loads((d / "config.json").read_text())["api_key"]
        tok = json.loads((d / "state" / "token.json").read_text())
    except (OSError, KeyError, json.JSONDecodeError):
        raise KiteUnavailable("No Kite login found in marketdata_service. " + LOGIN_HINT) from None
    if not key or not tok.get("access_token"):
        raise KiteUnavailable("No Kite login found in marketdata_service. " + LOGIN_HINT)
    if not _token_is_current(tok.get("login_time")):
        raise KiteUnavailable("Today's Kite login has not been done (the saved token is from an earlier day). " + LOGIN_HINT)
    return {"X-Kite-Version": "3", "Authorization": f"token {key}:{tok['access_token']}"}


def _get(path: str, headers: dict) -> object:
    if path not in ALLOWED_PATHS:  # belt and braces: nothing else can ever be requested
        raise ValueError("endpoint not allowed")
    try:
        r = requests.get(BASE + path, headers=headers, timeout=15)
    except requests.RequestException as e:
        raise KiteUnavailable(f"Could not reach Kite ({type(e).__name__}).") from None
    if r.status_code in (401, 403):
        raise KiteUnavailable("Kite rejected the saved login (expired or invalid). " + LOGIN_HINT)
    if r.status_code != 200:
        raise KiteUnavailable(f"Kite answered with status {r.status_code}.")
    try:
        return r.json()["data"]
    except (ValueError, KeyError):
        raise KiteUnavailable("Kite sent a reply this importer does not understand.") from None


def parse_fo_symbol(tradingsymbol: str, names: list[str], expiries: dict) -> dict | None:
    """NIFTY26DEC25000CE, NIFTY26D0825000CE, RELIANCE26DECFUT, M&M26DEC3000PE.
    `expiries` maps (name, year, month) -> the month's last expiry date."""
    s = str(tradingsymbol).upper().replace(" ", "")
    for name in sorted((n for n in names if s.startswith(n)), key=len, reverse=True):
        rest = s[len(name):]
        m = re.match(r"^(\d{2})([A-Z]{3})(?:(\d+(?:\.\d+)?)(CE|PE)|FUT)$", rest)
        if m and m.group(2) in MONTHS:
            ex = expiries.get((name, 2000 + int(m.group(1)), MONTHS[m.group(2)]))
            if ex:
                return {"symbol": name, "expiry": ex, "strike": float(m.group(3)) if m.group(3) else 0.0, "type": m.group(4) or "FUT"}
        m = re.match(r"^(\d{2})([1-9OND])(\d{2})(\d+(?:\.\d+)?)(CE|PE)$", rest)
        if m:
            try:
                ex = date(2000 + int(m.group(1)), WEEKLY_MONTH[m.group(2)], int(m.group(3)))
            except ValueError:
                continue
            return {"symbol": name, "expiry": ex, "strike": float(m.group(4)), "type": m.group(5)}
    return None


def _fo_reference() -> tuple[list[str], dict]:
    """Underlyings and their monthly expiries, from the NSE F&O file already on disk."""
    import duckdb

    from fnolab import config

    if not any((config.EOD_DIR / "fo").glob("*.parquet")):
        return INDEX_NAMES, {}
    src = f"read_parquet('{config.EOD_DIR}/fo/*.parquet')"
    rows = duckdb.connect().execute(
        f"""SELECT symbol, year(expiry), month(expiry), max(expiry)::DATE FROM {src}
            WHERE d = (SELECT max(d) FROM {src}) AND kind IN ('STF','IDF') GROUP BY 1, 2, 3""").fetchall()
    return sorted({r[0] for r in rows} | set(INDEX_NAMES)), {(r[0], r[1], r[2]): r[3] for r in rows}


def map_rows(holdings: list, positions: list, names: list[str], expiries: dict) -> dict:
    out_h, out_p, skipped = [], [], []
    for h in holdings or []:
        sym, exch = str(h.get("tradingsymbol", "")), str(h.get("exchange", ""))
        qty = (h.get("quantity") or 0) + (h.get("t1_quantity") or 0)
        if not qty:
            continue
        if exch != "NSE":
            skipped.append({"symbol": sym, "exchange": exch, "reason": "holding is not listed on NSE here; only NSE prices are available"})
            continue
        out_h.append({"symbol": re.sub(r"-(EQ|BE|BZ)$", "", sym), "qty": float(qty), "avg_price": float(h.get("average_price") or 0) or None})
    for p in positions or []:
        sym, exch, qty = str(p.get("tradingsymbol", "")), str(p.get("exchange", "")), p.get("quantity") or 0
        if not qty:
            continue
        if exch != "NFO":
            reason = "equity position, not yet a delivered holding" if exch in ("NSE", "BSE") else f"{exch} contracts are not supported"
            skipped.append({"symbol": sym, "exchange": exch, "reason": reason})
            continue
        c = parse_fo_symbol(sym, names, expiries)
        if c is None:
            skipped.append({"symbol": sym, "exchange": exch, "reason": "contract name not recognised"})
            continue
        out_p.append({**c, "expiry": c["expiry"].isoformat(), "qty": float(qty), "avg_price": float(p.get("average_price") or 0)})
    return {"holdings": out_h, "positions": out_p, "skipped": skipped}


def fetch() -> dict:
    """Two GET requests to Kite, then mapping. Raises KiteUnavailable with a safe message."""
    headers = _auth_header()
    holdings = _get("/portfolio/holdings", headers)
    positions = _get("/portfolio/positions", headers)
    net = positions.get("net", []) if isinstance(positions, dict) else []
    names, expiries = _fo_reference()
    return map_rows(holdings if isinstance(holdings, list) else [], net, names, expiries)
