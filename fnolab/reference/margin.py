"""Margin estimate for backtests: SPAN's 16 scenarios re-created with Black-76.

SPAN moves the price over seven steps of the exchange's scan range with implied
volatility up and down, adds two extreme moves of which a fraction is counted, and
takes the worst portfolio loss ("scan risk"). The exchange ships that arithmetic
precomputed per contract; this module reprices the legs itself so it can be done for
any historical day, using the exchange's own scan ranges where they are on file.

"Margin" here means scan risk plus exposure margin: what a broker blocks for the
position. Premium received on short options is not added (you hold it as cash) and
long-only positions need no margin beyond the premium paid.
"""
from __future__ import annotations

from datetime import date
from functools import lru_cache

import numpy as np
import yaml

from fnolab import config
from fnolab.options import bs

PRICE_STEPS = np.array([0, 1 / 3, -1 / 3, 2 / 3, -2 / 3, 1, -1])


@lru_cache(maxsize=1)
def params() -> dict:
    return yaml.safe_load((config.REFERENCE_DIR / "margin.yaml").read_text())


def scan_ranges(kind: str, symbol: str | None, on: date | None) -> dict:
    """Exchange scan ranges from the latest file dated before `on`, else the fallback."""
    p = params()
    out = {"price_scan_pct": p[kind]["price_scan_pct"], "vol_scan": p[kind]["vol_scan_abs"],
           "exposure_pct": p[kind]["exposure_pct"], "source": "fallback", "as_of": None}
    if symbol and on:
        from fnolab.data import span

        hit = span.params_before(symbol, on)
        if hit:
            out.update(price_scan_pct=hit["price_scan_pct"], vol_scan=hit["vol_scan"], source="exchange file", as_of=hit["as_of"])
    return out


def estimate(legs: list[dict], spot: float, kind: str = "index", symbol: str | None = None, on: date | None = None) -> dict:
    """legs: {cp: CE/PE/FUT, strike, side: +1/-1, qty, price, t_years[, expiry]}. Returns rupees.
    `expiry` (a date) lets the expiry-day add-on for short index options apply."""
    r = scan_ranges(kind, symbol, on)
    zero = {"total": 0.0, "scan": 0.0, "exposure": 0.0, "source": r["source"], "as_of": r["as_of"]}
    shorts = [l for l in legs if l["side"] < 0 or l["cp"] == "FUT"]
    if not legs or not shorts:
        return zero
    p = params()
    psr = r["price_scan_pct"] / 100
    moves = PRICE_STEPS * psr
    ext = np.array([1.0, -1.0]) * psr * p["extreme_mult"]
    loss = np.zeros((len(moves), 2))       # 7 price steps x vol up/down
    loss_ext = np.zeros(2)                 # two extreme moves, volatility unchanged
    for l in legs:
        signed = l["side"] * l["qty"]
        if l["cp"] == "FUT":
            loss -= (signed * spot * moves)[:, None]
            loss_ext -= signed * spot * ext
            continue
        call, T, K = l["cp"] == "CE", max(l["t_years"], 1 / 365 / 6), float(l["strike"])
        iv = bs.implied_vol(np.array([l["price"]]), spot, np.array([K]), T, call)[0]
        if not np.isfinite(iv):
            iv = 0.15  # deep in the money or a stale price: a typical index volatility
        for j, dv in enumerate((r["vol_scan"], -r["vol_scan"])):
            new = bs.price(spot * (1 + moves), K, T, max(iv + dv, 0.01), call)
            loss[:, j] -= signed * (new - l["price"])
        loss_ext -= signed * (bs.price(spot * (1 + ext), K, T, iv, call) - l["price"])
    scan = float(max(0.0, loss.max(), (loss_ext * p["extreme_cover"]).max()))
    exposure = sum(spot * l["qty"] for l in shorts) * r["exposure_pct"] / 100
    extra = p.get("expiry_day_elm") or {}
    if kind == "index" and on and extra and on >= extra["from"]:
        exposure += sum(spot * l["qty"] for l in legs if l["side"] < 0 and l["cp"] != "FUT" and l.get("expiry") == on) * extra["pct"] / 100
    return {"total": scan + exposure, "scan": scan, "exposure": float(exposure), "source": r["source"], "as_of": r["as_of"]}
