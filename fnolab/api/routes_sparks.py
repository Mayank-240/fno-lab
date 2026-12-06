"""Sparklines: recent adjusted closes for many symbols in one call (the screener's 60-day column)."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from fnolab import config
from fnolab.analysis import prices
from fnolab.api.serial import clean

router = APIRouter()


class SparkBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    symbols: list[str] = Field(max_length=80)
    days: int = Field(60, ge=20, le=250, strict=True)


@router.post("/api/stocks/sparks")
def sparks(body: SparkBody):
    if not prices.have_eod():
        raise HTTPException(409, "No NSE daily data yet. Run `uv run fnolab eod` in the project folder.")
    known = set(prices.symbols())
    syms = sorted({s.strip().upper() for s in body.symbols} & known)  # unknown symbols are dropped, never queried
    con = duckdb.connect()
    cm = f"read_parquet('{config.EOD_DIR}/cm/*.parquet')"
    as_of = con.execute(f"SELECT max(d) FROM {cm}").fetchone()[0]
    if not syms:
        return clean({"as_of": as_of, "sparks": {}})
    # One query for every symbol. The calendar window is generous (sessions are ~5 in 7 days, plus holidays);
    # the exact last `days + 1` sessions per symbol are kept below. The extra session gives the first day a
    # previous close, so a split or bonus on that day is still recognised.
    span = int(body.days * 1.6) + 20
    raw = con.execute(
        f"""SELECT symbol, d, arg_max(o, volume) o, arg_max(c, volume) c
            FROM {cm} WHERE symbol IN ({','.join('?' * len(syms))}) AND d >= ?
            GROUP BY symbol, d ORDER BY symbol, d""", [*syms, pd.Timestamp(as_of) - pd.Timedelta(days=span)]).df()
    out = {}
    for sym, g in raw.groupby("symbol", sort=False):
        g = g.drop(columns="symbol").iloc[-(body.days + 1):]
        if len(g) < 2:
            continue
        # The same split/bonus adjustment as the full history, run on the window only: the factors depend on
        # each day's own gap (and the official file), and the last close is never rescaled, so it matches
        # prices.history's latest adjusted close.
        h = prices.adjust(g, sym)
        adj = h["adj_c"].to_numpy()[1:] if len(h) > body.days else h["adj_c"].to_numpy()
        out[sym] = [round(float(x), 2) if np.isfinite(x) else None for x in adj]
    return clean({"as_of": as_of, "sparks": out})
