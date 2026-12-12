"""Signals: what is true for a stock today, and what happened after each signal in the past."""
from __future__ import annotations

import json

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from fnolab.analysis import prices, signal_test, signals, stock
from fnolab.api import jobs
from fnolab.api.serial import clean

router = APIRouter()

UNIVERSES = {
    "nifty50": "Nifty 50",
    "fo": "All F&O stocks",
    "nifty500": "Nifty 500",
}
CAVEATS = [
    "Entry is the open of the session after the signal; exit is the close after the stated number of sessions. Costs are not deducted.",
    "The edge is the average return after the signal minus the same stock's average over any period of that length.",
    "Global and macro signals are the same for every stock on a given day; the test shows how this stock behaved afterwards. "
    "A US close is used only from the next Indian session, and the test then buys at the following open, so the opening gap "
    "that follows a US move is not counted as profit.",
    "Daily prices, delivery and futures-and-options data start in March 2012; India VIX in May 2014; most global series in 2015.",
    "Stock lists are today's members applied to the whole history. Companies that left an index or stopped trading are "
    "missing, and today's members are the ones that did well, so results across many stocks over 2012 onward are flattered; "
    "the longer the history, the larger this effect.",
    "Splits and bonuses are adjusted from the exchange's records. Demergers are not: the day a company spins off a "
    "business shows as a large one-day fall.",
    "Trying many signals and horizons will turn up some that look good by chance: with a 90% range, about one row in ten "
    "shows a verdict when nothing is there, and there are well over a hundred rows per stock. Treat one good row as a lead, "
    "and check it with the test across many stocks.",
]


def _need_eod() -> None:
    if not prices.have_eod():
        raise HTTPException(409, "No NSE daily data yet. Run `uv run fnolab eod` in the project folder.")


def universe(key: str) -> list[str]:
    live = set(prices.symbols())
    if key == "nifty50":
        got = prices.nifty50()
    elif key == "fo":
        got = stock.fo_symbols()
    elif key == "nifty500":
        got = set(prices.sectors()["symbol"])
    else:
        raise HTTPException(422, "Unknown stock list.")
    return sorted(got & live)


def _signal(key: str) -> signals.Signal:
    sig = signals.REGISTRY.get(key)
    if sig is None:
        raise HTTPException(404, "No such signal.")
    return sig


def _params(sig: signals.Signal, given: dict | None) -> dict:
    try:
        return signals.clean_params(sig, given)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


def _symbol(symbol: str) -> str:
    symbol = symbol.upper()
    if symbol not in set(prices.symbols()):
        raise HTTPException(404, "No such stock.")
    return symbol


@router.get("/api/signals")
def list_signals():
    _need_eod()
    return clean({"signals": signals.catalogue(), "groups": list(signals.GROUPS), "horizons": list(signal_test.HORIZONS),
                  "min_events": signal_test.MIN_EVENTS, "caveats": CAVEATS,
                  "universes": [{"key": k, "label": v, "count": len(universe(k))} for k, v in UNIVERSES.items()]})


def _late_series(as_of: pd.Timestamp) -> list[dict]:
    """Daily global series whose newest value is more than three days older than the stock's latest session.

    Their publishers post late, so signals built on them describe that older date and can change at the next refresh.
    """
    try:
        from fnolab.data import macro
    except ImportError:
        return []
    late = []
    for c in macro.coverage():
        if c["frequency"].startswith("daily") and c["last"] and (as_of - pd.Timestamp(c["last"])).days > 3:
            late.append({"label": c["label"], "last": c["last"]})
    return late


@router.get("/api/signals/stock/{symbol}")
def stock_signals(symbol: str):
    """Every signal for one stock at default settings: whether it is true on the latest day and when it last fired."""
    _need_eod()
    symbol = _symbol(symbol)
    f = signals.frame(symbol)
    rows = []
    for c in signals.catalogue():
        sig = signals.REGISTRY[c["key"]]
        row = {"key": sig.key, "label": sig.label, "group": sig.group, "describe": sig.describe, "expect": sig.expect,
               "available": signals.available(sig, f), "on_now": None, "since": None, "last_fired": None, "fires": 0}
        if row["available"]:
            s = signals.evaluate(sig.key, symbol)
            pos = signal_test.onsets(s)
            latest = s.iloc[-1]
            row["on_now"] = None if pd.isna(latest) else bool(latest > 0.5)
            row["fires"] = int(len(pos))
            row["last_fired"] = f.index[pos[-1]] if len(pos) else None
            row["since"] = row["last_fired"] if row["on_now"] else None
        rows.append(row)
    out = {"symbol": symbol, "as_of": f.index[-1], "signals": rows, "levels": None, "late_series": _late_series(f.index[-1])}
    try:
        from fnolab.analysis import levels
    except ImportError:
        levels = None
    if levels is not None and stock.have_fo() and symbol in stock.fo_symbols():
        out["levels"] = levels.levels(symbol)
    return clean(out)


class TestBody(BaseModel):
    symbol: str
    signal: str
    params: dict | None = None


@router.post("/api/signals/test")
def test_signal(body: TestBody):
    _need_eod()
    sig = _signal(body.signal)
    out = signal_test.run(_symbol(body.symbol), sig.key, _params(sig, body.params))
    if out is None:
        raise HTTPException(404, "No price history for this stock.")
    return clean(out)


class PooledBody(BaseModel):
    universe: str
    signal: str
    params: dict | None = None


@router.post("/api/signals/pooled")
def start_pooled(body: PooledBody):
    """Runs the test across a whole stock list in the background; poll /api/jobs/{id}, then GET the result."""
    _need_eod()
    sig = _signal(body.signal)
    params = _params(sig, body.params)
    if body.universe not in UNIVERSES:
        raise HTTPException(422, "Unknown stock list.")
    return {"job_id": jobs.start("signal_pooled", {"universe": body.universe, "signal": sig.key, "params": params})}


@router.get("/api/signals/pooled/{job_id}")
def get_pooled(job_id: str):
    d = jobs.job_path(job_id)
    if d is None or not (d / "pooled.json").exists():
        raise HTTPException(404, "No such result.")
    return json.loads((d / "pooled.json").read_text())


@router.get("/api/signals/sensitivity/{symbol}")
def stock_sensitivity(symbol: str):
    """How the stock's daily move lines up with each outside factor, with and without the Nifty's own move."""
    _need_eod()
    symbol = _symbol(symbol)
    try:
        from fnolab.analysis import sensitivity
        from fnolab.data import macro
    except ImportError:
        raise HTTPException(409, "Global and macro data is not set up.") from None
    out = sensitivity.stock(symbol)
    rows = [{"key": k, **v} for k, v in out["factors"].items()]
    return clean({"symbol": symbol, "days": out["days"], "factors": rows, "coverage": macro.coverage(),
                  "notes": [
                      "Each figure compares the stock's move on a session with the factor's latest known move at that session's close. "
                      "For US series that is the previous night's US close.",
                      "Beyond the Nifty: the same comparison after taking out what the Nifty did that day. A stock that simply falls with "
                      "the market when the US falls shows a link in the first column and none in the second.",
                      "These describe moving together, not cause. With ten factors, about one reading in two stocks will pass the test by chance.",
                  ]})
