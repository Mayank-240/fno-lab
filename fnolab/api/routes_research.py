"""Research endpoints: the market screener and the volatility tools."""
from __future__ import annotations

import threading

from fastapi import APIRouter, HTTPException

from fnolab.analysis import prices, screener, stock, volatility
from fnolab.api.serial import clean

router = APIRouter()
_build_lock = threading.Lock()


@router.get("/api/screener")
def get_screener():
    if not prices.have_eod():
        raise HTTPException(409, "No NSE daily data yet. Run `uv run fnolab eod` in the project folder.")
    got = screener.load()
    if got is None:
        raise HTTPException(409, "The screener table has not been built yet. Build it from the Screener page or run `uv run fnolab eod`.")
    df, as_of = got
    return clean({"as_of": as_of, "stale": screener.is_stale(), "have_fo": stock.have_fo(), "columns": screener.COLUMNS,
                  "sectors": sorted(s for s in df["sector"].dropna().unique()), "rows": df})


@router.post("/api/screener/build")
def build_screener():
    if not prices.have_eod():
        raise HTTPException(409, "No NSE daily data yet. Run `uv run fnolab eod` in the project folder.")
    if not _build_lock.acquire(blocking=False):
        raise HTTPException(409, "The screener is already being rebuilt.")
    try:
        return clean(screener.build(log=lambda _m: None))
    finally:
        _build_lock.release()


@router.get("/api/volatility")
def list_volatility_symbols():
    if not stock.have_fo():
        raise HTTPException(409, "Daily F&O data is not downloaded. Run `uv run fnolab eod` in the project folder.")
    return volatility.symbols()


@router.get("/api/volatility/{symbol}")
def get_volatility(symbol: str, expiry: str | None = None):
    if not stock.have_fo():
        raise HTTPException(409, "Daily F&O data is not downloaded. Run `uv run fnolab eod` in the project folder.")
    try:
        out = volatility.analyse(symbol, expiry)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if out is None:
        raise HTTPException(404, "No F&O data for that symbol")
    return clean(out)
