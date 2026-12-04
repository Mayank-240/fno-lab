"""Portfolio what-if, stress test and the read-only Kite import."""
from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from fnolab.analysis import prices, stock
from fnolab.api.serial import clean
from fnolab.portfolio import kite_import, review, whatif

router = APIRouter()


class Holding(BaseModel):
    symbol: str
    qty: float
    avg_price: float | None = None


class Position(BaseModel):
    symbol: str
    expiry: str
    strike: float = 0
    type: str
    qty: float
    avg_price: float = 0


class Book(BaseModel):
    holdings: list[Holding] = []
    positions: list[Position] = []


class StressBody(Book):
    moves: list[float] | None = None


class WhatIfBody(BaseModel):
    before: Book
    after: Book


def _frames(book: Book) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if not prices.have_eod():
        raise HTTPException(409, "No NSE daily data yet. Run `uv run fnolab eod` in the project folder.")
    if book.holdings:
        raw = pd.DataFrame([h.model_dump() for h in book.holdings])
        hold = review.normalise(raw, {"symbol": "symbol", "qty": "qty", "avg_price": "avg_price"})
    else:
        hold = pd.DataFrame(columns=["symbol", "qty", "avg_price"])
    pos = None
    if book.positions:
        if not stock.have_fo():
            raise HTTPException(409, "Daily F&O data is not downloaded.")
        pos = pd.DataFrame([p.model_dump() for p in book.positions])
        pos["symbol"] = pos["symbol"].str.upper().str.strip()
        pos["type"] = pos["type"].str.upper()
        try:
            pos["expiry"] = pd.to_datetime(pos["expiry"])
        except Exception:
            raise HTTPException(422, "Expiry must be a date (YYYY-MM-DD).")
    return hold, pos


@router.post("/api/portfolio/stress")
def portfolio_stress(body: StressBody):
    hold, pos = _frames(body)
    if hold.empty and pos is None:
        raise HTTPException(422, "Give at least one holding or position.")
    if body.moves and (len(body.moves) > 12 or any(abs(m) > 90 for m in body.moves)):
        raise HTTPException(422, "Up to 12 moves, each within 90%.")
    return clean(whatif.stress(hold, pos, body.moves))


@router.post("/api/portfolio/whatif")
def portfolio_whatif(body: WhatIfBody):
    bh, bp = _frames(body.before)
    ah, ap = _frames(body.after)
    return clean(whatif.compare(bh, bp, ah, ap))


@router.post("/api/portfolio/import/kite")
def import_from_kite():
    """Reads holdings and positions from Kite with the login marketdata_service already has. Read-only."""
    try:
        return clean(kite_import.fetch())
    except kite_import.KiteUnavailable as e:
        raise HTTPException(409, str(e))
