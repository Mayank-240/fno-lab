"""Signal registry: named yes/no conditions on one stock's daily history.

A signal is a function `fn(frame, **params) -> pd.Series` aligned to `frame.index` (one row per session):
True where the condition holds at that day's CLOSE, False where it does not, NaN where it cannot be known
(not enough history, data missing). It may only use rows up to and including its own day; the tester
(signal_test.py) enters at the NEXT session's open, so anything that peeks ahead would be cheating.

Signals live in signals_price.py, signals_fo.py and signals_delivery.py and call `register(...)`.
Requests can only pick a registered key and numeric parameters inside each parameter's bounds;
nothing from a request is ever evaluated as code.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np
import pandas as pd

from fnolab.analysis import prices, stock

GROUPS = ("Trend and momentum", "Volume and delivery", "Futures and options", "Global and macro")


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    default: float
    lo: float
    hi: float
    step: float = 1
    integer: bool = True


@dataclass(frozen=True)
class Signal:
    key: str
    label: str            # short name, shown in lists
    group: str            # one of GROUPS
    describe: str         # one plain sentence: exactly when it is true
    fn: Callable[..., pd.Series]
    needs: str = "price"  # "price" | "fo" | "delivery" | "macro": which data must exist for the stock
    expect: str | None = None   # "up" / "down": the direction the signal is conventionally read as; None = no claim
    params: tuple[Param, ...] = field(default_factory=tuple)


REGISTRY: dict[str, Signal] = {}


def register(sig: Signal) -> Signal:
    if sig.key in REGISTRY:
        raise ValueError(f"signal {sig.key!r} is registered twice")
    if sig.group not in GROUPS or sig.needs not in ("price", "fo", "delivery", "macro") or sig.expect not in ("up", "down", None):
        raise ValueError(f"signal {sig.key!r} has a bad group, needs or expect")
    REGISTRY[sig.key] = sig
    return sig


def clean_params(sig: Signal, given: dict | None) -> dict:
    """Defaults for anything missing; raises ValueError for unknown keys, non-numbers or out-of-range values."""
    given = dict(given or {})
    out = {}
    for p in sig.params:
        v = given.pop(p.key, p.default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            raise ValueError(f"{p.label} must be a number.")
        if not p.lo <= v <= p.hi:
            raise ValueError(f"{p.label} must be between {p.lo:g} and {p.hi:g}.")
        out[p.key] = int(round(v)) if p.integer else float(v)
    if given:
        raise ValueError(f"Unknown setting: {', '.join(sorted(given))}.")
    return out


@lru_cache(maxsize=128)
def frame(symbol: str) -> pd.DataFrame:
    """Everything a signal may look at for one stock, one row per session, indexed by date.

    o h l c      split/bonus-adjusted prices          volume, turnover   as traded (shares, rupees)
    ret          adjusted close-to-close return        bench_o, bench_c   Nifty 50 open and close
    fut_oi, fut_px, pcr, put_oi, call_oi, atm_iv      from the daily F&O file (all expiries summed for OI); NaN before
                                                       the F&O history starts or when the stock is not in F&O
    deliv_qty, deliv_pct                               delivered shares and their share of traded shares, NaN where
                                                       the exchange file is missing
    m_*                                                global and macro series from fnolab/data/macro.py (the same for
                                                       every stock), each already shifted to what was KNOWN at that
                                                       session's close in India; see macro.COLUMNS for the list
    Treat the returned frame as read-only: it is cached.
    """
    h = prices.history(symbol)
    if h.empty:
        return pd.DataFrame()
    f = pd.DataFrame({
        "o": h["o"] * h["factor"], "h": h["h"] * h["factor"], "l": h["l"] * h["factor"], "c": h["adj_c"],
        "volume": h["volume"] / h["factor"], "turnover": h["turnover"], "ret": h["ret"],
    }).set_index(pd.DatetimeIndex(h["d"], name="d"))
    bench = prices.index_history("Nifty 50").set_index("d")
    f["bench_o"], f["bench_c"] = bench["o"].reindex(f.index), bench["c"].reindex(f.index)
    for col in ("fut_oi", "fut_px", "pcr", "put_oi", "call_oi", "atm_iv"):
        f[col] = np.nan
    if stock.have_fo():
        fo = stock.fo_history(symbol)
        if len(fo):
            fo = fo.set_index("d")
            for col in ("fut_oi", "fut_px", "pcr", "put_oi", "call_oi", "atm_iv"):
                f[col] = fo[col].reindex(f.index).astype(float)
    f["deliv_qty"], f["deliv_pct"] = np.nan, np.nan
    try:
        delivery = importlib.import_module("fnolab.data.delivery")
    except ModuleNotFoundError as e:
        if e.name != "fnolab.data.delivery":
            raise
    else:
        dv = delivery.history(symbol)  # DataFrame with columns d, deliv_qty, deliv_pct (may be empty)
        if len(dv):
            dv = dv.set_index("d")
            f["deliv_qty"] = dv["deliv_qty"].reindex(f.index).astype(float) / h["factor"].to_numpy()
            f["deliv_pct"] = dv["deliv_pct"].reindex(f.index).astype(float)
    try:
        macro = importlib.import_module("fnolab.data.macro")
    except ModuleNotFoundError as e:
        if e.name != "fnolab.data.macro":
            raise
    else:
        m = macro.aligned(f.index)  # DataFrame on the same index, columns named m_<key>
        for col in m.columns:
            f[col] = m[col].to_numpy()
    return f


def available(sig: Signal, f: pd.DataFrame) -> bool:
    """Whether the stock has the data this signal needs at all."""
    if f.empty:
        return False
    if sig.needs == "macro":
        cols = [c for c in f.columns if c.startswith("m_")]
        return bool(cols) and bool(f[cols].notna().any().any())
    col = {"price": "c", "fo": "fut_oi", "delivery": "deliv_pct"}[sig.needs]
    return bool(f[col].notna().any())


def evaluate(key: str, symbol: str, params: dict | None = None) -> pd.Series:
    """The signal as a float series on the stock's sessions: 1.0 true, 0.0 false, NaN unknown."""
    sig = REGISTRY[key]
    f = frame(symbol)
    if f.empty:
        return pd.Series(dtype=float)
    s = sig.fn(f, **clean_params(sig, params))
    s = pd.Series(s, index=f.index)
    return s.where(s.isna(), s.astype(float)).astype(float)


def catalogue() -> list[dict]:
    order = {g: i for i, g in enumerate(GROUPS)}
    sigs = sorted(REGISTRY.values(), key=lambda s: (order[s.group], s.label))
    return [{"key": s.key, "label": s.label, "group": s.group, "describe": s.describe, "needs": s.needs, "expect": s.expect,
             "params": [{"key": p.key, "label": p.label, "default": p.default, "lo": p.lo, "hi": p.hi, "step": p.step}
                        for p in s.params]} for s in sigs]


# ---------------------------------------------------------------- the reference signal (others live in signals_*.py)

def _above_average(f: pd.DataFrame, days: int) -> pd.Series:
    avg = f["c"].rolling(days).mean()
    return (f["c"] > avg).where(avg.notna())


register(Signal(
    key="above_average", label="Close above its moving average", group="Trend and momentum", expect="up",
    describe="The close is above the simple average of the last N closes (200 by default).",
    fn=_above_average, params=(Param("days", "Average length (sessions)", 200, 5, 400),)))

for _name in ("signals_price", "signals_fo", "signals_delivery", "signals_macro"):
    try:
        __import__(f"fnolab.analysis.{_name}")
    except ModuleNotFoundError as _e:
        if _e.name != f"fnolab.analysis.{_name}":
            raise
