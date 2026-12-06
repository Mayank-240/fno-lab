"""Futures-and-options signals: build-up patterns, put/call ratio, implied volatility, open-interest surges.

All read the F&O columns of `signals.frame()` (NaN before the F&O history starts in January 2024, or when the stock
is not in F&O), so every signal is NaN wherever an input it needs is missing. Definitions shared with
`stock.fo_summary` (build-up, IV percentile) are computed the same way here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fnolab.analysis.signals import Param, Signal, register

GROUP = "Futures and options"


def _finite(s: pd.Series) -> pd.Series:
    return s.astype(float).replace([np.inf, -np.inf], np.nan)


def _pct_change(s: pd.Series, n: int) -> pd.Series:
    """% change over n sessions, computed as in stock.fo_summary: (today / n sessions ago - 1) * 100."""
    s = s.astype(float)
    return _finite((s / s.shift(n) - 1) * 100)


def _mask(cond: pd.Series, *inputs: pd.Series) -> pd.Series:
    """cond as object True/False, NaN wherever any input is NaN."""
    ok = pd.concat(inputs, axis=1).notna().all(axis=1)
    return cond.astype(object).where(ok, np.nan)


# ---------------------------------------------------------------- build-up family

def _buildup(px_sign: int, oi_sign: int):
    def fn(f: pd.DataFrame, days: int, oi_pct: float) -> pd.Series:
        px, oi = _pct_change(f["fut_px"], days), _pct_change(f["fut_oi"], days)
        c_px = px > 0 if px_sign > 0 else px < 0
        c_oi = oi > oi_pct if oi_sign > 0 else oi < -oi_pct
        return _mask(c_px & c_oi, px, oi)
    return fn


def _buildup_params(n: int = 5, x: float = 3):
    return (Param("days", "Look-back (sessions)", n, 2, 20),
            Param("oi_pct", "Open interest change (%)", x, 1, 30, step=0.5, integer=False))


for _key, _label, _ps, _os, _exp, _desc in (
    ("long_buildup", "Long build-up", 1, 1, "up",
     "Over the last 5 sessions the near-month futures price rose and total futures open interest rose by more than 3%."),
    ("short_buildup", "Short build-up", -1, 1, "down",
     "Over the last 5 sessions the near-month futures price fell and total futures open interest rose by more than 3%."),
    ("short_covering", "Short covering", 1, -1, "up",
     "Over the last 5 sessions the near-month futures price rose and total futures open interest fell by more than 3%."),
    ("long_unwinding", "Long unwinding", -1, -1, "down",
     "Over the last 5 sessions the near-month futures price fell and total futures open interest fell by more than 3%."),
):
    register(Signal(key=_key, label=_label, group=GROUP, describe=_desc, fn=_buildup(_ps, _os), needs="fo",
                    expect=_exp, params=_buildup_params()))


# ---------------------------------------------------------------- put/call ratio

def _pcr_high(f: pd.DataFrame, level: float) -> pd.Series:
    p = _finite(f["pcr"])
    return _mask(p > level, p)


def _pcr_low(f: pd.DataFrame, level: float) -> pd.Series:
    p = _finite(f["pcr"])
    return _mask(p < level, p)


def _pcr_jump(f: pd.DataFrame, days: int, rise_pct: float) -> pd.Series:
    ch = _pct_change(_finite(f["pcr"]), days)
    return _mask(ch > rise_pct, ch)


register(Signal(
    key="pcr_high", label="High put/call ratio", group=GROUP, needs="fo", expect=None,
    describe="Put open interest across all expiries is more than 1.3 times call open interest; traders read this "
             "both as fear (bearish) and as a crowded bet that tends to reverse (bullish), so no direction is assumed.",
    fn=_pcr_high, params=(Param("level", "Ratio above", 1.3, 0.5, 3, step=0.05, integer=False),)))
register(Signal(
    key="pcr_low", label="Low put/call ratio", group=GROUP, needs="fo", expect=None,
    describe="Put open interest across all expiries is less than 0.6 times call open interest; traders read this "
             "both as optimism (bullish) and as complacency that tends to reverse (bearish), so no direction is assumed.",
    fn=_pcr_low, params=(Param("level", "Ratio below", 0.6, 0.2, 1.5, step=0.05, integer=False),)))
register(Signal(
    key="pcr_jump", label="Put/call ratio jumped", group=GROUP, needs="fo", expect=None,
    describe="The put/call open-interest ratio is more than 25% higher than it was 5 sessions ago; this is read "
             "both ways, so no direction is assumed.",
    fn=_pcr_jump, params=(Param("days", "Look-back (sessions)", 5, 2, 20),
                          Param("rise_pct", "Rise of more than (%)", 25, 5, 200, step=1, integer=False))))


# ---------------------------------------------------------------- implied volatility

IV_MIN_READINGS = 60


def iv_percentile(iv: pd.Series, days: int) -> pd.Series:
    """Per session: % of the non-missing ATM IV readings in the last `days` sessions (today included) that are
    strictly below today's reading, the definition stock.fo_summary uses. NaN when today's IV is missing or the
    window has fewer than 60 readings."""
    iv = _finite(iv)

    def pct(w: np.ndarray) -> float:
        today = w[-1]
        if not np.isfinite(today):
            return np.nan
        w = w[np.isfinite(w)]
        return float((w < today).sum() / len(w) * 100)

    out = iv.rolling(days, min_periods=IV_MIN_READINGS).apply(pct, raw=True)
    return out.where(iv.notna())


def _iv_rank_high(f: pd.DataFrame, days: int, pct: float) -> pd.Series:
    r = iv_percentile(f["atm_iv"], days)
    return _mask(r > pct, r)


def _iv_rank_low(f: pd.DataFrame, days: int, pct: float) -> pd.Series:
    r = iv_percentile(f["atm_iv"], days)
    return _mask(r < pct, r)


def realised_vol(f: pd.DataFrame, days: int) -> pd.Series:
    """Annualised close-to-close volatility of the last `days` daily returns, in percent (as volatility.history)."""
    return f["ret"].astype(float).rolling(days).std() * np.sqrt(252) * 100


def _iv_above_realised(f: pd.DataFrame, days: int, gap: float) -> pd.Series:
    iv, rv = _finite(f["atm_iv"]), realised_vol(f, days)
    return _mask(iv - rv > gap, iv, rv)


def _iv_below_realised(f: pd.DataFrame, days: int, gap: float) -> pd.Series:
    iv, rv = _finite(f["atm_iv"]), realised_vol(f, days)
    return _mask(rv - iv > gap, iv, rv)


register(Signal(
    key="iv_rank_high", label="Implied volatility near its yearly high", group=GROUP, needs="fo", expect=None,
    describe="Today's at-the-money implied volatility is higher than more than 80% of its daily readings over the "
             "last 252 sessions (at least 60 readings needed).",
    fn=_iv_rank_high, params=(Param("days", "Window (sessions)", 252, 60, 500),
                              Param("pct", "Higher than (% of readings)", 80, 50, 99))))
register(Signal(
    key="iv_rank_low", label="Implied volatility near its yearly low", group=GROUP, needs="fo", expect=None,
    describe="Fewer than 20% of the daily at-the-money implied volatility readings over the last 252 sessions are "
             "below today's reading (at least 60 readings needed).",
    fn=_iv_rank_low, params=(Param("days", "Window (sessions)", 252, 60, 500),
                             Param("pct", "Higher than at most (% of readings)", 20, 1, 50))))
register(Signal(
    key="iv_above_realised", label="Implied volatility above realised", group=GROUP, needs="fo", expect=None,
    describe="Today's at-the-money implied volatility is more than 5 percentage points above the stock's actual "
             "volatility over the last 20 sessions (annualised, from daily closes).",
    fn=_iv_above_realised, params=(Param("days", "Realised window (sessions)", 20, 10, 120),
                                   Param("gap", "By more than (points)", 5, 0, 50, step=0.5, integer=False))))
register(Signal(
    key="iv_below_realised", label="Implied volatility below realised", group=GROUP, needs="fo", expect=None,
    describe="The stock's actual volatility over the last 20 sessions (annualised, from daily closes) is above "
             "today's at-the-money implied volatility.",
    fn=_iv_below_realised, params=(Param("days", "Realised window (sessions)", 20, 10, 120),
                                   Param("gap", "By more than (points)", 0, 0, 50, step=0.5, integer=False))))


# ---------------------------------------------------------------- open-interest extremes

def _oi_surge(f: pd.DataFrame, days: int, pct: float) -> pd.Series:
    oi = _finite(f["fut_oi"])
    avg = oi.shift(1).rolling(days).mean()
    return _mask(oi >= avg * (1 + pct / 100), oi, avg)


register(Signal(
    key="oi_surge", label="Futures open interest surge", group=GROUP, needs="fo", expect=None,
    describe="Total futures open interest is at least 30% above its average over the previous 20 sessions "
             "(today not included in the average).",
    fn=_oi_surge, params=(Param("days", "Average over (sessions)", 20, 5, 120),
                          Param("pct", "At least this much above (%)", 30, 5, 300, step=1, integer=False))))
