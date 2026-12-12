"""Dated lookups: charges and lot sizes."""
from __future__ import annotations

from bisect import bisect_right
from datetime import date
from functools import lru_cache

import duckdb
import yaml

from fnolab import config


@lru_cache(maxsize=1)
def _charges() -> dict:
    return yaml.safe_load((config.REFERENCE_DIR / "charges.yaml").read_text())


def _as_of(rows: list, d: date) -> float:
    dates = [r[0] for r in rows]
    i = bisect_right(dates, d) - 1
    return float(rows[max(i, 0)][1])


def trade_charges(exchange: str, kind: str, side: int, px: float, qty: int, d: date) -> dict:
    """Charges for one fill. kind is 'OPT' or 'FUT'; side is +1 buy, -1 sell."""
    if exchange == "MCX":
        from fnolab.reference import mcx

        return mcx.trade_charges(kind, side, px, qty, d)
    c = _charges()
    value = px * qty
    brokerage = float(c["brokerage_per_order"])
    stt = value * _as_of(c["stt"][f"{kind}_sell"], d) if side < 0 else 0.0
    txn = value * _as_of(c["exchange_txn"][exchange][kind], d)
    sebi = value * float(c["sebi_fee"])
    stamp = value * float(c["stamp_duty"][kind]) if side > 0 else 0.0
    gst = (brokerage + txn + sebi) * float(c["gst"])
    return {"brokerage": brokerage, "stt": stt, "exchange": txn, "sebi": sebi, "stamp": stamp, "gst": gst}


def exercise_charges(side: int, intrinsic: float, qty: int, d: date, exchange: str = "NSE") -> dict:
    """Expiry settlement: long in-the-money options pay STT on intrinsic value."""
    if exchange == "MCX":
        from fnolab.reference import mcx

        return mcx.exercise_charges(side, intrinsic, qty)
    z = {"brokerage": 0.0, "stt": 0.0, "exchange": 0.0, "sebi": 0.0, "stamp": 0.0, "gst": 0.0}
    if side > 0 and intrinsic > 0:
        z["stt"] = intrinsic * qty * _as_of(_charges()["stt"]["OPT_exercise"], d)
    return z


@lru_cache(maxsize=8)
def _bhav_lots(name: str) -> dict:
    """expiry -> [(first date this lot applied, lot), ...]. A contract's lot can change mid-life."""
    files = sorted((config.EOD_DIR / "fo").glob("*.parquet"))
    rows = duckdb.connect().execute(
        f"""SELECT expiry::DATE, lot, min(d)::DATE FROM read_parquet('{config.EOD_DIR}/fo/*.parquet')
            WHERE symbol = ? AND kind IN ('IDO','IDF') AND lot IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 3""",
        [name],
    ).fetchall() if files else []
    bse = config.EOD_DIR / "bse_lots.parquet"  # SENSEX: lot sizes sampled from BSE's derivatives bhavcopy
    if not rows and bse.exists():
        rows = duckdb.connect().execute(
            f"SELECT expiry::DATE, lot, min(d)::DATE FROM read_parquet('{bse}') WHERE symbol = ? GROUP BY 1, 2 ORDER BY 1, 3",
            [name],
        ).fetchall()
    out: dict = {}
    for expiry, lot, first in rows:
        out.setdefault(expiry, []).append((first, int(lot)))
    return out


@lru_cache(maxsize=1)
def _fallback_lots() -> dict:
    return yaml.safe_load((config.REFERENCE_DIR / "lots.yaml").read_text())


def lot_size(name: str, expiry: date, on: date | None = None) -> tuple[int, str]:
    """Lot size of a contract and where the number came from ('bhavcopy' or 'fallback')."""
    if config.UNDERLYINGS.get(name, {}).get("exchange") == "MCX":
        from fnolab.reference import mcx

        return mcx.multiplier(name)  # rupees per point per lot, so qty x price move = rupees
    hit = _bhav_lots(name).get(expiry)
    if hit:
        return int(_as_of(hit, on or expiry)), "bhavcopy"
    rows = _fallback_lots().get(name)
    if not rows:
        return 1, "unknown"
    return int(_as_of(rows, expiry)), "fallback"


def charges_table() -> dict:
    """The charges file flattened for display."""
    c = _charges()
    rows = []
    labels = (("OPT_sell", "STT, options sold (on premium)"), ("FUT_sell", "STT, futures sold"),
              ("OPT_exercise", "STT, long options settled in the money (on intrinsic)"))
    for k, label in labels:
        rows += [{"charge": label, "from": str(d), "rate_pct": r * 100} for d, r in c["stt"][k]]
    for ex, kinds in c["exchange_txn"].items():
        for k, sched in kinds.items():
            what = "options (on premium)" if k == "OPT" else "futures"
            rows += [{"charge": f"{ex} transaction charge, {what}", "from": str(d), "rate_pct": r * 100} for d, r in sched]
    return {"brokerage_per_order": c["brokerage_per_order"], "gst_pct": c["gst"] * 100, "sebi_fee_pct": c["sebi_fee"] * 100,
            "stamp_opt_pct": c["stamp_duty"]["OPT"] * 100, "stamp_fut_pct": c["stamp_duty"]["FUT"] * 100, "rows": rows}


@lru_cache(maxsize=1)
def _vix() -> tuple[list, list]:
    if not any((config.EOD_DIR / "idx").glob("*.parquet")):
        return [], []
    rows = duckdb.connect().execute(
        f"""SELECT d::DATE, c FROM read_parquet('{config.EOD_DIR}/idx/*.parquet')
            WHERE "index" = 'India VIX' AND c IS NOT NULL ORDER BY 1""").fetchall()
    return [r[0] for r in rows], [float(r[1]) for r in rows]


def vix_prev_close(d: date) -> float:
    """India VIX close of the last session BEFORE d (daily data only; NaN before May 2014)."""
    days, vals = _vix()
    i = bisect_right(days, d - __import__("datetime").timedelta(days=1)) - 1
    return vals[i] if i >= 0 and (d - days[i]).days <= 7 else float("nan")


@lru_cache(maxsize=1)
def events() -> dict:
    """date -> label, from reference/events.yaml (user-editable)."""
    p = config.REFERENCE_DIR / "events.yaml"
    if not p.exists():
        return {}
    out = {}
    for label, dates in (yaml.safe_load(p.read_text()) or {}).items():
        for x in dates or []:
            out[x if isinstance(x, date) else date.fromisoformat(str(x))] = label
    return out


INDEX_NAMES = {"NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank"}


@lru_cache(maxsize=4)
def _index_closes(name: str) -> dict:
    if name not in INDEX_NAMES or not any((config.EOD_DIR / "idx").glob("*.parquet")):
        return {}
    rows = duckdb.connect().execute(
        f"""SELECT d::DATE, c FROM read_parquet('{config.EOD_DIR}/idx/*.parquet') WHERE "index" = ? AND c IS NOT NULL""",
        [INDEX_NAMES[name]]).fetchall()
    return {r[0]: float(r[1]) for r in rows}


def final_settlement(name: str, d: date) -> float | None:
    """The exchange's final settlement price for index contracts expiring on d.

    Checked against NSE's F&O file: on all 224 NIFTY and BANKNIFTY expiry days from 2024 the
    settlement price of every expiring option equals the index's official closing value
    (itself an average of the last half hour), which is what this returns. None when the
    daily index file has no row: before March 2012, SENSEX and MCX.
    """
    return _index_closes(name).get(d)
