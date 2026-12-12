"""Global and macro signals: conditions on the m_* columns of `signals.frame()` (see fnolab/data/macro.py).

Each signal is the same for every stock on a given day; the tester then shows how the chosen stock behaved after
it. The m_* columns already hold only what was public at each Indian session's close (US closes from the previous
US session, Tokyo from the same day, monthly figures after an assumed release lag), and every function here uses
only rows up to and including its own day: changes over N sessions are `x / x.shift(N)`, windows are causal
`rolling(N)` with the default min_periods, so missing inputs give NaN, never a guess.

"Sessions" here are Indian trading sessions. A US value repeats on the Indian session after a US holiday.
No `expect` is set: these are conditions, not claims about direction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fnolab.analysis.signals import Param, Signal, register

GROUP = "Global and macro"


def _m(f: pd.DataFrame, key: str) -> pd.Series:
    col = f"m_{key}"
    if col in f.columns:
        return f[col].astype(float)
    return pd.Series(np.nan, index=f.index, dtype=float)


def _known(cond: pd.Series, *inputs: pd.Series) -> pd.Series:
    ok = pd.Series(True, index=cond.index)
    for s in inputs:
        ok &= s.notna()
    return cond.where(ok)


def _pct_over(x: pd.Series, days: int) -> pd.Series:
    """Percentage change over `days` sessions."""
    return (x / x.shift(days) - 1) * 100


def _reg(key, label, describe, fn, *params):
    register(Signal(key=key, label=label, group=GROUP, describe=describe, fn=fn, needs="macro", expect=None,
                    params=tuple(params)))


def _days(default, lo=1, hi=60):
    return Param("days", "Over how many sessions", default, lo, hi)


def _pct(default, lo, hi, step=0.5, label="Move (%)"):
    return Param("pct", label, default, lo, hi, step, integer=False)


def _bp(default, lo, hi, step=5):
    return Param("bp", "Move (basis points)", default, lo, hi, step, integer=False)


def _window(default, lo=20, hi=500):
    return Param("days", "Window (sessions)", default, lo, hi)


# ---------------------------------------------------------------- generic shapes

def _rose_pct(key):
    def fn(f, pct, days):
        x = _m(f, key)
        ch = _pct_over(x, days)
        return _known(ch > pct, ch)
    return fn


def _fell_pct(key):
    def fn(f, pct, days):
        x = _m(f, key)
        ch = _pct_over(x, days)
        return _known(ch < -pct, ch)
    return fn


def _rose_bp(key):
    def fn(f, bp, days):
        x = _m(f, key)
        ch = (x - x.shift(days)) * 100
        return _known(ch > bp, ch)
    return fn


def _fell_bp(key):
    def fn(f, bp, days):
        x = _m(f, key)
        ch = (x - x.shift(days)) * 100
        return _known(ch < -bp, ch)
    return fn


def _at_high(key):
    def fn(f, days):
        x = _m(f, key)
        mx = x.rolling(days).max()
        return _known(x >= mx, x, mx)
    return fn


def _at_low(key):
    def fn(f, days):
        x = _m(f, key)
        mn = x.rolling(days).min()
        return _known(x <= mn, x, mn)
    return fn


def _chg_below(key):
    def fn(f, pct):
        ch = _m(f, key)
        return _known(ch < -pct, ch)
    return fn


def _chg_above(key):
    def fn(f, pct):
        ch = _m(f, key)
        return _known(ch > pct, ch)
    return fn


def _level_above(key):
    def fn(f, level):
        x = _m(f, key)
        return _known(x > level, x)
    return fn


# ---------------------------------------------------------------- rupee and dollar

_reg("rupee_weakened", "Rupee weakened against the dollar",
     "The dollar's price in rupees rose by more than 1% over the last 5 sessions (NSE's daily reference rate); "
     "a weaker rupee is often read as helping exporters such as IT services and hurting importers.",
     _rose_pct("usdinr"), _pct(1.0, 0.1, 10, 0.1), _days(5))
_reg("rupee_strengthened", "Rupee strengthened against the dollar",
     "The dollar's price in rupees fell by more than 1% over the last 5 sessions (NSE's daily reference rate).",
     _fell_pct("usdinr"), _pct(1.0, 0.1, 10, 0.1), _days(5))
_reg("rupee_low", "Rupee at a multi-session low",
     "The dollar's price in rupees is at its highest of the last 60 sessions, i.e. the rupee is at a 60-session low.",
     _at_high("usdinr"), _window(60))
_reg("rupee_high", "Rupee at a multi-session high",
     "The dollar's price in rupees is at its lowest of the last 60 sessions, i.e. the rupee is at a 60-session high.",
     _at_low("usdinr"), _window(60))
_reg("dollar_up", "Dollar index rose",
     "The Fed's broad dollar index (as published, about a week late) rose by more than 1% over the last 10 sessions.",
     _rose_pct("dollar"), _pct(1.0, 0.1, 10, 0.1), _days(10))
_reg("dollar_down", "Dollar index fell",
     "The Fed's broad dollar index (as published, about a week late) fell by more than 1% over the last 10 sessions.",
     _fell_pct("dollar"), _pct(1.0, 0.1, 10, 0.1), _days(10))

# ---------------------------------------------------------------- US rates and credit


def _curve_inverted(f):
    a, b = _m(f, "us2y"), _m(f, "us10y")
    return _known(a > b, a, b)


_reg("us10y_rose", "US 10-year yield rose",
     "The US 10-year Treasury yield known at India's close rose by more than 20 basis points over the last 10 sessions.",
     _rose_bp("us10y"), _bp(20, 5, 150), _days(10))
_reg("us10y_fell", "US 10-year yield fell",
     "The US 10-year Treasury yield known at India's close fell by more than 20 basis points over the last 10 sessions.",
     _fell_bp("us10y"), _bp(20, 5, 150), _days(10))
_reg("us_curve_inverted", "US yield curve inverted",
     "The US 2-year Treasury yield is above the 10-year yield (as of the latest US close); an inverted curve is "
     "conventionally read as a recession warning for the US.", _curve_inverted)
_reg("hy_spread_widened", "US junk-bond spread widened",
     "The ICE BofA US high-yield spread rose by more than 30 basis points over the last 10 sessions (as published, "
     "with its one-day delay); wider spreads are conventionally read as rising credit stress.",
     _rose_bp("hy_spread"), _bp(30, 5, 300), _days(10))


def _fed_moved(sign):
    def fn(f, days):
        x = _m(f, "fed_target")
        ch = x - x.shift(days)
        return _known(ch * sign > 0.001, ch)
    return fn


_reg("fed_hiked", "US Fed raised its target rate",
     "The upper bound of the US Fed funds target is higher than it was 5 sessions earlier.", _fed_moved(1), _days(5, 1, 20))
_reg("fed_cut", "US Fed cut its target rate",
     "The upper bound of the US Fed funds target is lower than it was 5 sessions earlier.", _fed_moved(-1), _days(5, 1, 20))

# ---------------------------------------------------------------- US equities (the overnight cue)


def _sp500_below_average(f, days):
    x = _m(f, "sp500")
    avg = x.rolling(days).mean()
    return _known(x < avg, x, avg)


_reg("sp500_fell", "S&P 500 fell overnight",
     "The S&P 500 fell by more than 1.5% in its latest session before India's close (normally the previous night).",
     _chg_below("sp500_chg"), _pct(1.5, 0.25, 10, 0.25))
_reg("sp500_rose", "S&P 500 rose overnight",
     "The S&P 500 rose by more than 1.5% in its latest session before India's close (normally the previous night).",
     _chg_above("sp500_chg"), _pct(1.5, 0.25, 10, 0.25))
_reg("nasdaq_fell", "Nasdaq fell overnight",
     "The Nasdaq Composite fell by more than 2% in its latest session before India's close (normally the previous night).",
     _chg_below("nasdaq_chg"), _pct(2.0, 0.25, 10, 0.25))
_reg("nasdaq_rose", "Nasdaq rose overnight",
     "The Nasdaq Composite rose by more than 2% in its latest session before India's close (normally the previous night).",
     _chg_above("nasdaq_chg"), _pct(2.0, 0.25, 10, 0.25))
_reg("sp500_below_average", "S&P 500 below its long average",
     "The S&P 500 known at India's close is below its average over the last 200 Indian sessions.",
     _sp500_below_average, _window(200))
_reg("sp500_high", "S&P 500 at a multi-session high",
     "The S&P 500 known at India's close is at its highest of the last 252 Indian sessions.", _at_high("sp500"), _window(252))
_reg("us_vix_above", "US VIX high",
     "The US VIX (latest US close) is above 25; a high VIX is conventionally read as fear in US markets.",
     _level_above("us_vix"), Param("level", "VIX level", 25, 10, 80, 1, integer=False))
_reg("us_vix_jump", "US VIX jumped",
     "The US VIX rose by more than 20% in its latest session before India's close.",
     _chg_above("us_vix_chg"), _pct(20, 5, 100, 5))

# ---------------------------------------------------------------- commodities

_reg("crude_up", "Crude oil rose",
     "Brent crude (latest London close) rose by more than 5% over the last 5 sessions; costlier oil is often read as "
     "negative for India, a large oil importer.", _rose_pct("brent"), _pct(5, 1, 40), _days(5))
_reg("crude_down", "Crude oil fell",
     "Brent crude (latest London close) fell by more than 5% over the last 5 sessions.", _fell_pct("brent"),
     _pct(5, 1, 40), _days(5))
_reg("crude_high", "Crude oil at a multi-session high",
     "Brent crude (latest London close) is at its highest of the last 60 sessions.", _at_high("brent"), _window(60))
_reg("gold_up", "Gold rose (in rupees)",
     "The GOLDBEES gold ETF (gold in rupees) rose by more than 3% over the last 10 sessions.", _rose_pct("gold"),
     _pct(3, 0.5, 30), _days(10))

# ---------------------------------------------------------------- Asia and India

_reg("nikkei_fell", "Nikkei fell today",
     "Japan's Nikkei 225 fell by more than 1.5% in its latest session (normally the same day; Tokyo closes before India).",
     _chg_below("nikkei_chg"), _pct(1.5, 0.25, 10, 0.25))
_reg("nikkei_rose", "Nikkei rose today",
     "Japan's Nikkei 225 rose by more than 1.5% in its latest session (normally the same day; Tokyo closes before India).",
     _chg_above("nikkei_chg"), _pct(1.5, 0.25, 10, 0.25))
_reg("india_vix_above", "India VIX high",
     "India VIX closed above 20; a high India VIX is conventionally read as fear in Indian markets.",
     _level_above("india_vix"), Param("level", "India VIX level", 20, 8, 80, 1, integer=False))
_reg("india_vix_jump", "India VIX jumped",
     "India VIX rose by more than 15% in the day.", _chg_above("india_vix_chg"), _pct(15, 2, 100, 1))


def _callrate(sign):
    def fn(f, bp):
        ch = _m(f, "in_callrate_chg") * 100
        return _known(ch * sign > bp, ch)
    return fn


_reg("india_callrate_up", "Indian call money rate rose (monthly)",
     "The latest published monthly average of India's overnight call money rate is more than 15 basis points above the "
     "month before (published with an assumed lag of one to two months; this follows, but is not, the RBI policy rate).",
     _callrate(1), _bp(15, 5, 100))
_reg("india_callrate_down", "Indian call money rate fell (monthly)",
     "The latest published monthly average of India's overnight call money rate is more than 15 basis points below the "
     "month before (published with an assumed lag of one to two months; this follows, but is not, the RBI policy rate).",
     _callrate(-1), _bp(15, 5, 100))

# ---------------------------------------------------------------- RBI, inflation and industry


def _repo_moved(sign):
    def fn(f, days):
        x = _m(f, "in_repo")
        ch = x - x.shift(days)
        return _known(ch * sign > 0.001, ch)
    return fn


_reg("india_repo_hike", "RBI raised the repo rate",
     "The RBI policy repo rate is higher than it was 5 sessions earlier (used from the day after the BIS dates the "
     "change, so one or two sessions after the announcement; unknown for recent weeks the BIS has not yet posted).",
     _repo_moved(1), _days(5, 1, 60))
_reg("india_repo_cut", "RBI cut the repo rate",
     "The RBI policy repo rate is lower than it was 5 sessions earlier (used from the day after the BIS dates the "
     "change, so one or two sessions after the announcement; unknown for recent weeks the BIS has not yet posted).",
     _repo_moved(-1), _days(5, 1, 60))


def _cpi_moved(sign):
    def fn(f, bp):
        ch = _m(f, "in_cpi_chg") * 100
        return _known(ch * sign > bp, ch)
    return fn


_reg("india_cpi_rose", "India CPI inflation rose (monthly)",
     "India's year-on-year consumer price inflation at the latest published month is more than 25 basis points above "
     "the month before (used from the 1st of the second month after the reference month).",
     _cpi_moved(1), _bp(25, 5, 200))
_reg("india_cpi_fell", "India CPI inflation fell (monthly)",
     "India's year-on-year consumer price inflation at the latest published month is more than 25 basis points below "
     "the month before (used from the 1st of the second month after the reference month).",
     _cpi_moved(-1), _bp(25, 5, 200))
_reg("india_cpi_above", "India CPI inflation high",
     "India's latest published year-on-year consumer price inflation is above 6%, the top of the RBI's tolerance band.",
     _level_above("in_cpi"), Param("level", "Inflation (%)", 6, 0, 15, 0.25, integer=False))


def _iip_below(f, level):
    x = _m(f, "in_iip_yoy")
    return _known(x < level, x)


_reg("india_iip_slow", "India industrial production growth weak",
     "Year-on-year growth of India's industrial production (OECD index, latest month published, used from the 1st of "
     "the third month after it) is below 2%.",
     _iip_below, Param("level", "Growth (%)", 2, -20, 20, 0.5, integer=False))
_reg("india_iip_strong", "India industrial production growth strong",
     "Year-on-year growth of India's industrial production (OECD index, latest month published, used from the 1st of "
     "the third month after it) is above 6%.",
     _level_above("in_iip_yoy"), Param("level", "Growth (%)", 6, -20, 30, 0.5, integer=False))
