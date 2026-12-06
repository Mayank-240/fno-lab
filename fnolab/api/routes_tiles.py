"""Market today: the latest value of a few Indian and world series, for the home page tiles.

Each tile shows a series on its OWN dates (not aligned to Indian sessions): the latest published value, the date it
belongs to, and how many calendar days that is before the latest NSE session on disk. Only cached readers are used.
"""
from __future__ import annotations

import duckdb
import pandas as pd
from fastapi import APIRouter, HTTPException

from fnolab import config
from fnolab.analysis import prices
from fnolab.api.serial import clean

router = APIRouter()

SPARK = 60
LATE_DAYS = 3

# (key, label, index name in data/eod/idx, unit, change unit, volatility page symbol)
INDIA = [
    ("nifty", "Nifty 50", "Nifty 50", "index points", "%", "NIFTY"),
    ("banknifty", "Nifty Bank", "Nifty Bank", "index points", "%", "BANKNIFTY"),
    ("india_vix", "India VIX", "India VIX", "index points", "pts", "NIFTY"),
]
# (macro key, short label, unit, change unit, fixed note)
WORLD = [
    ("usdinr", "US dollar in rupees", "₹ per $", "%", None),
    ("sp500", "S&P 500", "index points", "%", None),
    ("nasdaq", "Nasdaq", "index points", "%", None),
    ("us10y", "US 10-year yield", "% a year", "bp", None),
    ("us_vix", "US VIX", "index points", "pts", None),
    ("brent", "Brent crude", "$ per barrel", "%", None),
    ("gold", "Gold (GOLDBEES)", "₹ per unit", "%", "Gold fund price in rupees"),
    ("nikkei", "Nikkei 225", "index points", "%", None),
]


def _decimals(change_unit: str, last: float) -> int:
    if change_unit == "bp":
        return 3
    return 1 if abs(last) >= 1000 else 2


def _latest_idx() -> tuple[pd.Timestamp | None, set[str]]:
    """Latest session date and the index names in the newest yearly file of data/eod/idx (one small file)."""
    files = sorted((config.EOD_DIR / "idx").glob("*.parquet"))
    if not files:
        return None, set()
    con = duckdb.connect()
    names = {r[0] for r in con.execute(f'SELECT DISTINCT "index" FROM read_parquet(\'{files[-1]}\')').fetchall()}
    last = con.execute(f"SELECT max(d) FROM read_parquet('{files[-1]}')").fetchone()[0]
    return (pd.Timestamp(last) if last is not None else None), names


def _latest_cm() -> pd.Timestamp | None:
    files = sorted((config.EOD_DIR / "cm").glob("*.parquet"))
    if not files:
        return None
    last = duckdb.connect().execute(f"SELECT max(d) FROM read_parquet('{files[-1]}')").fetchone()[0]
    return pd.Timestamp(last) if last is not None else None


def _tile(key: str, label: str, group: str, s: pd.Series, unit: str, change_unit: str, note: str | None,
          as_of: pd.Timestamp, link: str | None = None) -> dict | None:
    s = s.dropna()
    if s.empty:
        return None
    s = s.iloc[-SPARK:]
    dec = _decimals(change_unit, float(s.iloc[-1]))
    spark = [round(float(v), dec) for v in s.to_numpy()]
    value = spark[-1]
    change = None
    if len(spark) >= 2:
        prev = spark[-2]
        if change_unit == "%":
            pct = (value / prev - 1) * 100 if prev else None
            change = None if pct is None else (round(pct, 2) or round(pct, 4))  # keep the sign of a tiny move
        elif change_unit == "bp":
            change = round((value - prev) * 100, 1)
        else:
            change = round(value - prev, 2)
    d = pd.Timestamp(s.index[-1]).normalize()
    days_old = max(0, int((as_of - d).days))
    notes = [note] if note else []
    if days_old > LATE_DAYS:
        notes.append(f"Published several days late ({days_old} days before the latest NSE session)")
    return {"key": key, "label": label, "group": group, "value": value, "unit": unit, "change": change,
            "change_unit": change_unit, "date": d, "days_old": days_old, "spark": spark,
            "note": "; ".join(notes) or None, "link": link}


@router.get("/api/market/tiles")
def market_tiles():
    if not prices.have_eod():
        raise HTTPException(409, "No NSE daily data yet. Run `uv run fnolab eod` in the project folder.")
    idx_last, names = _latest_idx()
    as_of = idx_last or _latest_cm()
    if as_of is None:
        raise HTTPException(409, "No NSE daily data yet. Run `uv run fnolab eod` in the project folder.")
    as_of = as_of.normalize()
    tiles = []
    for key, label, name, unit, cu, vol in INDIA:
        if name not in names:
            continue
        h = prices.index_history(name)
        s = pd.Series(h["c"].to_numpy(float), index=pd.DatetimeIndex(h["d"]))
        t = _tile(key, label, "India", s, unit, cu, None, as_of, f"/volatility?symbol={vol}")
        if t:
            tiles.append(t)
    try:
        from fnolab.data import macro
    except ImportError:
        macro = None
    if macro is not None:
        for key, label, unit, cu, note in WORLD:
            if key not in macro.COLUMNS:
                continue
            try:
                s = macro.raw(key)
            except Exception:  # a missing file or a series that cannot be read: leave that tile out
                continue
            t = _tile(key, label, "World", s, unit, cu, note, as_of)
            if t:
                tiles.append(t)
    return clean({"as_of": as_of, "tiles": tiles})
