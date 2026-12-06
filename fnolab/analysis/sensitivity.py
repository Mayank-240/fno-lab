"""How a stock's daily return moves with each global or macro factor, as India could actually see it.

For each factor the daily change is the change, from one Indian session to the next, in the value KNOWN at that
session's close (fnolab/data/macro.aligned). For US series that is the latest US session before India's close, so
the regression measures India's reaction to the overnight US move, not a same-clock-time co-movement. The stock's
return is its adjusted close-to-close return on the same Indian session.

    beta             stock % move per 1% factor move (per 10 bp for yields and spreads), least squares with intercept
    corr, t, n       correlation, t-statistic of beta, number of sessions used
    beta_ex_market   the same after removing the Nifty: the stock's return is first regressed on the Nifty 50's same-
    corr_ex_market   session return and the residual is used. A stock that only follows the market shows ~0 here.
    t_ex_market

The Fed's broad dollar index is left out: it is published weekly, so its aligned value is a weekly step and its
session-to-session change is zero on most days. The high-yield spread is published a day late, so its beta measures
the reaction to a two-day-old move. Rupee, gold, India VIX and the Nikkei are same-session co-movements, not
reactions to something already known before the session opened.

Plain numpy least squares; nothing here is a forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fnolab.analysis import prices
from fnolab.data import macro

MIN_N = 250
MIN_T = 2.0

# key -> (how the change is measured, unit per beta, phrase for "each <unit> ...")
_FACTORS = {
    "usdinr": ("pct", "the rupee weakens (dollar up 1% in rupees)", "for each 1% the rupee weakens against the dollar"),
    "us10y": ("bp10", "10 bp rise in the US 10-year yield", "for each 10 basis-point rise in the US 10-year yield"),
    "hy_spread": ("bp10", "10 bp widening of the US high-yield spread (seen two days late: published after India's next close)", "for each 10 basis points the US junk-bond spread widens"),
    "sp500": ("pct", "1% rise in the S&P 500 (latest US session)", "for each 1% the S&P 500 rose in its latest session"),
    "nasdaq": ("pct", "1% rise in the Nasdaq (latest US session)", "for each 1% the Nasdaq rose in its latest session"),
    "us_vix": ("pct", "1% rise in the US VIX", "for each 1% rise in the US VIX"),
    "brent": ("pct", "1% rise in Brent crude", "for each 1% rise in Brent crude"),
    "gold": ("pct", "1% rise in gold in rupees (GOLDBEES)", "for each 1% rise in gold (in rupees)"),
    "nikkei": ("pct", "1% rise in the Nikkei 225 (same day)", "for each 1% the Nikkei rose"),
    "india_vix": ("pct", "1% rise in India VIX", "for each 1% rise in India VIX"),
}


def factors() -> list[dict]:
    out = []
    for key, (how, per, _) in _FACTORS.items():
        meta = macro.COLUMNS[key]
        out.append({"key": key, "label": meta["label"], "unit": meta["unit"],
                    "change": "percentage change from the previous Indian session" if how == "pct"
                    else "change in basis points from the previous Indian session (beta per 10 bp)",
                    "beta_per": per})
    return out


def factor_changes(m: pd.DataFrame) -> pd.DataFrame:
    """Session-to-session change of each factor's aligned value: % for prices, units of 10 bp for yields/spreads."""
    out = pd.DataFrame(index=m.index)
    for key, (how, _, _) in _FACTORS.items():
        x = m.get(f"m_{key}")
        if x is None:
            out[key] = np.nan
            continue
        x = x.astype(float)
        out[key] = (x / x.shift(1) - 1) * 100 if how == "pct" else (x - x.shift(1)) * 100 / 10
    return out


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Slope, correlation, t-statistic of y = a + b x."""
    n = len(x)
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan
    X = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    s2 = resid @ resid / (n - 2)
    se = np.sqrt(s2 / ((x - x.mean()) @ (x - x.mean())))
    return float(coef[1]), float(np.corrcoef(x, y)[0, 1]), float(coef[1] / se) if se > 0 else np.nan


def _residual(y: np.ndarray, mkt: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(y)), mkt])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ coef


def _num(x: float) -> str:
    x = abs(x)
    return f"{x:.2f}" if x >= 0.1 else f"{x:.2g}"


def _reading(key: str, r: dict) -> str:
    phrase = _FACTORS[key][2]
    if r["n"] >= MIN_N and np.isfinite(r["t_ex_market"]) and abs(r["t_ex_market"]) >= MIN_T:
        b = r["beta_ex_market"]
        return f"Tends to {'rise' if b > 0 else 'fall'} about {_num(b)}% {phrase}, beyond what the Nifty does."
    if r["n"] >= MIN_N and np.isfinite(r["t"]) and abs(r["t"]) >= MIN_T:
        b = r["beta"]
        return (f"Tends to {'rise' if b > 0 else 'fall'} about {_num(b)}% {phrase}, "
                "but no more than its link to the Nifty explains.")
    return "No clear relationship in this period."


def compute(stock_ret: pd.Series, nifty_ret: pd.Series, changes: pd.DataFrame, days: int = 750) -> dict:
    """Core arithmetic on aligned inputs (all indexed by session). Returns per-factor statistics."""
    out = {}
    for key in _FACTORS:
        x = changes[key] if key in changes else pd.Series(np.nan, index=stock_ret.index)
        df = pd.DataFrame({"y": stock_ret * 100, "m": nifty_ret * 100, "x": x}).replace([np.inf, -np.inf], np.nan).dropna()
        df = df.iloc[-days:]
        n = len(df)
        b, c, t = _ols(df["x"].to_numpy(), df["y"].to_numpy())
        if n >= 3:
            res = _residual(df["y"].to_numpy(), df["m"].to_numpy())
            be, ce, te = _ols(df["x"].to_numpy(), res)
        else:
            be = ce = te = np.nan
        r = {"beta": b, "corr": c, "t": t, "n": n, "beta_ex_market": be, "corr_ex_market": ce, "t_ex_market": te,
             "first": str(df.index.min().date()) if n else None, "last": str(df.index.max().date()) if n else None}
        r["reading"] = _reading(key, r)
        out[key] = r
    return out


def stock(symbol: str, days: int = 750) -> dict:
    h = prices.history(symbol)
    if h.empty:
        return {"symbol": symbol, "factors": {}}
    idx = pd.DatetimeIndex(h["d"])
    ret = pd.Series(h["ret"].to_numpy(float), index=idx)
    nifty = prices.index_history("Nifty 50").set_index("d")["ret"]
    nifty.index = pd.DatetimeIndex(nifty.index)
    ch = factor_changes(macro.aligned(idx))
    res = compute(ret, nifty.reindex(idx), ch, days)
    for key, r in res.items():
        r["label"] = macro.COLUMNS[key]["label"]
        r["beta_per"] = _FACTORS[key][1]
    return {"symbol": symbol, "days": days, "factors": res}


def table(symbols: list[str], days: int = 750) -> pd.DataFrame:
    """One row per symbol: `<factor>.beta_ex_market` and `<factor>.t_ex_market` for every factor."""
    rows = []
    for s in symbols:
        f = stock(s, days)["factors"]
        row = {"symbol": s}
        for key in _FACTORS:
            r = f.get(key, {})
            row[f"{key}.beta_ex_market"] = r.get("beta_ex_market", np.nan)
            row[f"{key}.t_ex_market"] = r.get("t_ex_market", np.nan)
        rows.append(row)
    return pd.DataFrame(rows).set_index("symbol") if rows else pd.DataFrame()
