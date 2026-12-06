"""Price-only signals: new highs and lows, breakouts, average crosses, strength against the Nifty, volume surges, RSI.

Every function uses only the price columns of `signals.frame()` (o h l c, volume, turnover, ret, bench_o, bench_c)
and only rows up to and including its own day. Windows are causal pandas `rolling` windows with the default
min_periods (= the window), so a short history gives NaN, never a guess. "Previous N sessions" means
`shift(1).rolling(N)`, which leaves today out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fnolab.analysis.signals import Param, Signal, register

TREND, VOLUME = "Trend and momentum", "Volume and delivery"


def _known(cond: pd.Series, *inputs: pd.Series) -> pd.Series:
    """`cond` where every input is known, NaN elsewhere (a comparison with NaN would otherwise say False)."""
    ok = pd.Series(True, index=cond.index)
    for s in inputs:
        ok &= s.notna()
    return cond.where(ok)


def _nan(f: pd.DataFrame) -> pd.Series:
    return pd.Series(np.nan, index=f.index, dtype=float)


# ---------------------------------------------------------------- new highs and lows

def _new_high(f: pd.DataFrame, days: int) -> pd.Series:
    c = f["c"]
    mx = c.rolling(days).max()
    return _known(c >= mx, c, mx)


def _new_low(f: pd.DataFrame, days: int) -> pd.Series:
    c = f["c"]
    mn = c.rolling(days).min()
    return _known(c <= mn, c, mn)


def _near_high(f: pd.DataFrame, pct: float, days: int = 252) -> pd.Series:
    c = f["c"]
    mx = c.rolling(days).max()
    return _known(c * 100 >= mx * (100 - pct), c, mx)   # (mx - c) / mx <= pct%, written without division


def _deep_drawdown(f: pd.DataFrame, pct: float, days: int = 252) -> pd.Series:
    c = f["c"]
    mx = c.rolling(days).max()
    return _known(c * 100 <= mx * (100 - pct), c, mx)


# ---------------------------------------------------------------- breakout from a narrow range

def _range_breakout(f: pd.DataFrame, days: int, pct: float) -> pd.Series:
    c, prev_c = f["c"], f["c"].shift(1)
    hi = f["h"].shift(1).rolling(days).max()
    lo = f["l"].shift(1).rolling(days).min()
    narrow = (hi - lo) * 100 < prev_c * pct      # range narrower than pct% of the close the day before
    return _known((c > hi) & narrow, c, prev_c, hi, lo)


# ---------------------------------------------------------------- average crosses

def _averages(f: pd.DataFrame, fast: int, slow: int):
    return f["c"].rolling(fast).mean(), f["c"].rolling(slow).mean()


def _golden_cross(f: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    if fast >= slow:
        return _nan(f)
    a, b = _averages(f, fast, slow)
    return _known(a > b, a, b)


def _death_cross(f: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    if fast >= slow:
        return _nan(f)
    a, b = _averages(f, fast, slow)
    return _known(a < b, a, b)


# ---------------------------------------------------------------- strength against the Nifty 50

def _rs_diff(f: pd.DataFrame, days: int) -> pd.Series:
    """Stock's % change over the last `days` sessions minus Nifty's over the same sessions, in percentage points."""
    c, b = f["c"], f["bench_c"]
    return (c / c.shift(days) - b / b.shift(days)) * 100


def _rs_high(f: pd.DataFrame, days: int, pct: float) -> pd.Series:
    d = _rs_diff(f, days)
    return _known(d > pct, d)


def _rs_low(f: pd.DataFrame, days: int, pct: float) -> pd.Series:
    d = _rs_diff(f, days)
    return _known(d < -pct, d)


def _rs_line_high(f: pd.DataFrame, days: int) -> pd.Series:
    ratio = f["c"] / f["bench_c"]
    mx = ratio.rolling(days).max()
    return _known(ratio >= mx, ratio, mx)


# ---------------------------------------------------------------- volume surges

def _surge(f: pd.DataFrame, times: float, days: int):
    v = f["volume"]
    avg = v.shift(1).rolling(days).mean()        # previous `days` sessions, today left out
    return v >= times * avg, (v, avg, f["c"], f["c"].shift(1))


def _volume_surge_up(f: pd.DataFrame, times: float, days: int) -> pd.Series:
    big, inputs = _surge(f, times, days)
    return _known(big & (f["c"] > f["c"].shift(1)), *inputs)


def _volume_surge_down(f: pd.DataFrame, times: float, days: int) -> pd.Series:
    big, inputs = _surge(f, times, days)
    return _known(big & (f["c"] < f["c"].shift(1)), *inputs)


# ---------------------------------------------------------------- RSI

def rsi(c: pd.Series, length: int) -> pd.Series:
    """Wilder's RSI. The first value comes after `length` day-to-day changes: their plain average seeds the average
    gain and loss, after which each day does avg = (avg * (length - 1) + today) / length. A missing close restarts the
    count. No losses in the window gives 100; no movement at all gives NaN."""
    x = c.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    count, sg, sl, ag, al = 0, 0.0, 0.0, 0.0, 0.0
    for i in range(1, len(x)):
        d = x[i] - x[i - 1]
        if np.isnan(d):
            count, sg, sl = 0, 0.0, 0.0
            continue
        g, l = max(d, 0.0), max(-d, 0.0)
        count += 1
        if count < length:
            sg += g; sl += l
            continue
        if count == length:
            ag, al = (sg + g) / length, (sl + l) / length
        else:
            ag, al = (ag * (length - 1) + g) / length, (al * (length - 1) + l) / length
        if al == 0:
            out[i] = 100.0 if ag > 0 else np.nan
        else:
            out[i] = 100 - 100 / (1 + ag / al)
    return pd.Series(out, index=c.index)


def _oversold(f: pd.DataFrame, level: float, length: int) -> pd.Series:
    r = rsi(f["c"], length)
    return _known(r < level, r)


def _overbought(f: pd.DataFrame, level: float, length: int) -> pd.Series:
    r = rsi(f["c"], length)
    return _known(r > level, r)


# ---------------------------------------------------------------- registration

_YEAR = Param("days", "Look-back (sessions)", 252, 20, 500)
_RS_DAYS = Param("days", "Look-back (sessions)", 126, 20, 252)
_RS_PCT = Param("pct", "Gap (percentage points)", 10, 0, 100, step=0.5, integer=False)
_CROSS = (Param("fast", "Short average (sessions)", 50, 5, 100), Param("slow", "Long average (sessions)", 200, 50, 400))
_SURGE = (Param("times", "Volume multiple", 3, 1.5, 20, step=0.5, integer=False),
          Param("days", "Average over previous (sessions)", 20, 5, 120))
_RSI_LEN = Param("length", "RSI length (sessions)", 14, 5, 50)

register(Signal(
    key="new_high", label="New high close", group=TREND, expect="up", fn=_new_high, params=(_YEAR,),
    describe="Today's close is the highest close of the last N sessions, today included (252 by default, about one year)."))

register(Signal(
    key="new_low", label="New low close", group=TREND, expect="down", fn=_new_low, params=(_YEAR,),
    describe="Today's close is the lowest close of the last N sessions, today included (252 by default, about one year)."))

register(Signal(
    key="range_breakout", label="Breakout from a narrow range", group=TREND, expect="up", fn=_range_breakout,
    params=(Param("days", "Range length (sessions)", 60, 10, 250),
            Param("pct", "Maximum range width (%)", 20, 5, 60, step=0.5, integer=False)),
    describe="Today's close is above the highest high of the previous N sessions (60 by default, today not counted), "
             "and over those sessions the gap between the highest high and the lowest low was less than X% of "
             "the previous day's close (20% by default)."))

register(Signal(
    key="golden_cross", label="Short average above long average", group=TREND, expect="up", fn=_golden_cross,
    params=_CROSS,
    describe="The average close of the last 50 sessions is above the average close of the last 200 sessions "
             "(both lengths can be changed), so the first such day is when the short average crosses above the long one."))

register(Signal(
    key="death_cross", label="Short average below long average", group=TREND, expect="down", fn=_death_cross,
    params=_CROSS,
    describe="The average close of the last 50 sessions is below the average close of the last 200 sessions "
             "(both lengths can be changed), so the first such day is when the short average crosses below the long one."))

register(Signal(
    key="relative_strength_high", label="Beating the Nifty 50", group=TREND, expect="up", fn=_rs_high,
    params=(_RS_DAYS, _RS_PCT),
    describe="The stock's percentage change over the last N sessions (126 by default, about six months) is more than "
             "X percentage points (10 by default) better than the Nifty 50's change over the same sessions."))

register(Signal(
    key="relative_strength_low", label="Lagging the Nifty 50", group=TREND, expect="down", fn=_rs_low,
    params=(_RS_DAYS, _RS_PCT),
    describe="The stock's percentage change over the last N sessions (126 by default, about six months) is more than "
             "X percentage points (10 by default) worse than the Nifty 50's change over the same sessions."))

register(Signal(
    key="rs_line_new_high", label="Stock-to-Nifty ratio at a new high", group=TREND, expect="up", fn=_rs_line_high,
    params=(_YEAR,),
    describe="The stock's close divided by the Nifty 50's close is the highest it has been in the last N sessions, "
             "today included (252 by default), meaning the stock has never been further ahead of the index in that time."))

register(Signal(
    key="volume_surge_up", label="Volume surge on an up day", group=VOLUME, expect="up", fn=_volume_surge_up,
    params=_SURGE,
    describe="Today's traded volume is at least X times (3 by default) its average over the previous N sessions "
             "(20 by default, today not counted), and today's close is higher than yesterday's."))

register(Signal(
    key="volume_surge_down", label="Volume surge on a down day", group=VOLUME, expect="down", fn=_volume_surge_down,
    params=_SURGE,
    describe="Today's traded volume is at least X times (3 by default) its average over the previous N sessions "
             "(20 by default, today not counted), and today's close is lower than yesterday's."))

register(Signal(
    key="near_52w_high", label="Near its 52-week high", group=TREND, expect="up", fn=_near_high,
    params=(Param("pct", "Within (%)", 5, 0.5, 25, step=0.5, integer=False),),
    describe="Today's close is no more than X% (5% by default) below the highest close of the last 252 sessions, "
             "today included."))

register(Signal(
    key="deep_drawdown", label="Far below its 52-week high", group=TREND, expect=None, fn=_deep_drawdown,
    params=(Param("pct", "At least (%) below", 30, 5, 90, step=0.5, integer=False),),
    describe="Today's close is at least X% (30% by default) below the highest close of the last 252 sessions, "
             "today included."))

register(Signal(
    key="oversold_rsi", label="RSI below a low level", group=TREND, expect="up", fn=_oversold,
    params=(Param("level", "RSI level", 30, 5, 50), _RSI_LEN),
    describe="The 14-session RSI, a 0 to 100 score that is low when recent daily falls have outweighed recent daily "
             "rises, is below 30 (both numbers can be changed)."))

register(Signal(
    key="overbought_rsi", label="RSI above a high level", group=TREND, expect="down", fn=_overbought,
    params=(Param("level", "RSI level", 70, 50, 95), _RSI_LEN),
    describe="The 14-session RSI, a 0 to 100 score that is high when recent daily rises have outweighed recent daily "
             "falls, is above 70 (both numbers can be changed)."))
