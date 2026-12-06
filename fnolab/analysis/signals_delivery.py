"""Delivery signals: how much of the traded quantity was actually delivered (fnolab/data/delivery.py).

Uses `deliv_qty` (split-adjusted delivered shares), `deliv_pct` (0-100) and the adjusted close `c` of
`signals.frame()`. Only rows up to and including each day are used. Windows are causal pandas `rolling`
windows with the default min_periods (= the window), so a short history, or a single missing delivery day
inside a window, gives NaN rather than a guess. "Previous N sessions" means `rolling(N).mean().shift(1)`,
which leaves today out.
"""
from __future__ import annotations

import pandas as pd

from fnolab.analysis.signals import Param, Signal, register

VOLUME = "Volume and delivery"


def _known(cond: pd.Series, *inputs: pd.Series) -> pd.Series:
    """`cond` where every input is known, NaN elsewhere (a comparison with NaN would otherwise say False)."""
    ok = pd.Series(True, index=cond.index)
    for s in inputs:
        ok &= s.notna()
    return cond.where(ok)


def _high_delivery(f: pd.DataFrame, pts: float, days: int) -> pd.Series:
    p = f["deliv_pct"]
    avg = p.rolling(days).mean().shift(1)
    return _known(p - avg >= pts, p, avg)


def _qty_surge(f: pd.DataFrame, mult: float, days: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    q = f["deliv_qty"]
    avg = q.rolling(days).mean().shift(1)
    return q >= mult * avg, q, avg


def _delivery_surge_up(f: pd.DataFrame, mult: float, days: int) -> pd.Series:
    surge, q, avg = _qty_surge(f, mult, days)
    c, prev = f["c"], f["c"].shift(1)
    return _known(surge & (c > prev), q, avg, c, prev)


def _delivery_surge_down(f: pd.DataFrame, mult: float, days: int) -> pd.Series:
    surge, q, avg = _qty_surge(f, mult, days)
    c, prev = f["c"], f["c"].shift(1)
    return _known(surge & (c < prev), q, avg, c, prev)


def _rising_delivery_trend(f: pd.DataFrame, pts: float) -> pd.Series:
    p, c = f["deliv_pct"], f["c"]
    short, long_ = p.rolling(5).mean(), p.rolling(60).mean()
    ma = c.rolling(50).mean()
    return _known((short - long_ > pts) & (c > ma), short, long_, c, ma)


def _low_delivery_rally(f: pd.DataFrame, pct: float, days: int) -> pd.Series:
    p, c = f["deliv_pct"], f["c"]
    past = c.shift(days)
    recent = p.rolling(days).mean()            # the N sessions of the move, today included
    before = p.rolling(60).mean().shift(days)  # the 60 sessions before those
    return _known((c * 100 > past * (100 + pct)) & (recent < before), c, past, recent, before)


_SURGE = (Param("mult", "Times the average delivered quantity", 2.5, 1.5, 20, step=0.1, integer=False),
          Param("days", "Average length (sessions)", 20, 5, 120))

register(Signal(
    key="high_delivery", label="High delivery percentage", group=VOLUME, needs="delivery", expect=None,
    fn=_high_delivery,
    params=(Param("pts", "Points above the average", 15, 5, 60, step=0.5, integer=False),
            Param("days", "Average length (sessions)", 20, 5, 120)),
    describe="Today's delivery percentage is at least 15 percentage points above its average over the previous "
             "20 sessions (today not counted)."))

register(Signal(
    key="delivery_surge_up", label="Delivery surge on an up day", group=VOLUME, needs="delivery", expect="up",
    fn=_delivery_surge_up, params=_SURGE,
    describe="Today's delivered quantity is at least 2.5 times its average over the previous 20 sessions "
             "(today not counted), and today's close is higher than yesterday's."))

register(Signal(
    key="delivery_surge_down", label="Delivery surge on a down day", group=VOLUME, needs="delivery", expect="down",
    fn=_delivery_surge_down, params=_SURGE,
    describe="Today's delivered quantity is at least 2.5 times its average over the previous 20 sessions "
             "(today not counted), and today's close is lower than yesterday's."))

register(Signal(
    key="rising_delivery_trend", label="Rising delivery trend", group=VOLUME, needs="delivery", expect="up",
    fn=_rising_delivery_trend,
    params=(Param("pts", "Points the short average is above the long", 5, 1, 40, step=0.5, integer=False),),
    describe="The average delivery percentage of the last 5 sessions is more than 5 percentage points above that "
             "of the last 60 sessions (both including today), and today's close is above the average close of the "
             "last 50 sessions."))

register(Signal(
    key="low_delivery_rally", label="Rally on low delivery", group=VOLUME, needs="delivery", expect="down",
    fn=_low_delivery_rally,
    params=(Param("pct", "Minimum rise (%)", 10, 2, 50, step=0.5, integer=False),
            Param("days", "Rally length (sessions)", 10, 3, 40)),
    describe="The close is more than 10% above the close 10 sessions earlier, while the average delivery "
             "percentage of the last 10 sessions (today included) is below its average over the 60 sessions "
             "before them."))
