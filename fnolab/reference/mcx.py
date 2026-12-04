"""MCX lot multipliers and charges (see mcx.yaml for sources and what is unverified)."""
from __future__ import annotations

from bisect import bisect_right
from datetime import date
from functools import lru_cache

import yaml

from fnolab import config


@lru_cache(maxsize=1)
def _ref() -> dict:
    return yaml.safe_load((config.REFERENCE_DIR / "mcx.yaml").read_text())


@lru_cache(maxsize=1)
def _general() -> dict:
    return yaml.safe_load((config.REFERENCE_DIR / "charges.yaml").read_text())


def _as_of(rows: list, d: date) -> float:
    i = bisect_right([r[0] for r in rows], d) - 1
    return float(rows[max(i, 0)][1])


def multiplier(name: str) -> tuple[int, str]:
    """(rupees per 1.00 of price per lot, source label)."""
    m = _ref()["multiplier"].get(name)
    return (int(m), "mcx.yaml") if m else (1, "unknown")


def trade_charges(kind: str, side: int, px: float, qty: int, d: date) -> dict:
    """Same keys as rules.trade_charges; CTT is reported under 'stt'."""
    c, g = _ref()["charges"], _general()
    value = px * qty
    brokerage = float(g["brokerage_per_order"])
    ctt = value * float(c["ctt"][f"{kind}_sell"]) if side < 0 else 0.0
    txn = value * _as_of(c["exchange_txn"][kind], d)
    sebi = value * float(g["sebi_fee"])
    stamp = value * float(c["stamp_duty"][kind]) if side > 0 else 0.0
    gst = (brokerage + txn + sebi) * float(g["gst"])
    return {"brokerage": brokerage, "stt": ctt, "exchange": txn, "sebi": sebi, "stamp": stamp, "gst": gst}


def exercise_charges(side: int, intrinsic: float, qty: int) -> dict:
    z = {"brokerage": 0.0, "stt": 0.0, "exchange": 0.0, "sebi": 0.0, "stamp": 0.0, "gst": 0.0}
    if side > 0 and intrinsic > 0:
        z["stt"] = intrinsic * qty * float(_ref()["charges"]["ctt_exercise"])
    return z
