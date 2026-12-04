"""Performance statistics from a run's daily P&L and trade log."""
from __future__ import annotations

import numpy as np
import pandas as pd


def drawdown(equity: pd.Series) -> pd.Series:
    return equity - equity.cummax().clip(lower=0)


def summary(trades: pd.DataFrame, daily: pd.DataFrame, capital: float) -> dict:
    if daily.empty:
        return {"note": "no trading days in range"}
    pnl = daily["pnl"]
    eq = daily["equity"]
    dd = drawdown(eq)
    years = max((daily["date"].iloc[-1] - daily["date"].iloc[0]).days / 365.25, 1 / 365.25)
    out = {
        "net_pnl": float(eq.iloc[-1]),
        "days_in_test": int(len(daily)),
        "years": round(years, 2),
        "max_drawdown": float(dd.min()),
        "max_drawdown_pct_of_capital": float(dd.min() / capital * 100) if capital else None,
        "annual_return_pct_of_capital": float(eq.iloc[-1] / capital / years * 100) if capital else None,
        "sharpe_daily": float(pnl.mean() / pnl.std() * np.sqrt(252)) if pnl.std() > 0 else None,
        "best_day": float(pnl.max()),
        "worst_day": float(pnl.min()),
    }
    if "margin" in daily.columns and daily["margin"].max() > 0:
        used = daily["margin"][daily["margin"] > 0]
        out["peak_margin_estimate"] = float(used.max())
        out["typical_margin_estimate"] = float(used.median())
        out["annual_return_pct_of_peak_margin"] = float(eq.iloc[-1] / years / used.max() * 100)
        if capital:
            out["days_margin_above_capital"] = int((daily["margin"] > capital).sum())
    out["return_over_max_drawdown"] = (
        float(out["net_pnl"] / years / abs(out["max_drawdown"])) if out["max_drawdown"] < 0 else None)
    if trades.empty:
        out.update({"legs_traded": 0, "trades": 0})
        return out
    t = trades.copy()
    t["entry_day"] = t["entry_time"].dt.normalize()
    grp = t.groupby("group")["net_pnl"].sum()  # one "trade" = one entry of the whole structure
    wins, losses = grp[grp > 0], grp[grp <= 0]
    streak = longest = 0
    for x in grp:
        streak = streak + 1 if x <= 0 else 0
        longest = max(longest, streak)
    out.update({
        "trades": int(len(grp)),
        "legs_traded": int(len(t)),
        "win_rate_pct": float(len(wins) / len(grp) * 100),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "expectancy_per_trade": float(grp.mean()),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if losses.sum() < 0 else None,
        "longest_losing_streak": int(longest),
        "gross_pnl": float(t["gross_pnl"].sum()),
        "total_costs": float(t["costs"].sum()),
        "costs_pct_of_gross": float(t["costs"].sum() / abs(t["gross_pnl"].sum()) * 100) if t["gross_pnl"].sum() else None,
        "points_pnl": float((t["points"] * t["lots"]).sum()),
        "stale_fill_pct": float((t["stale_fills"] > 0).mean() * 100),
        "fallback_lot_pct": float((t["lot_source"] != "bhavcopy").mean() * 100),
    })
    return out


def breakdowns(trades: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if trades.empty:
        return {}
    t = trades.copy()
    first = t.groupby("group").agg(entry=("entry_time", "min"), expiry=("expiry", "min"), net=("net_pnl", "sum"))
    first["Weekday"] = first["entry"].dt.day_name()
    first["Year"] = first["entry"].dt.year
    first["Month"] = first["entry"].dt.strftime("%Y-%m")
    first["Days to expiry"] = np.busday_count(first["entry"].values.astype("datetime64[D]"),
                                              first["expiry"].values.astype("datetime64[D]"))

    def agg(col, order=None):
        g = first.groupby(col)["net"].agg(Trades="count", Net="sum", Average="mean",
                                          WinRate=lambda s: (s > 0).mean() * 100)
        return g.reindex([o for o in order if o in g.index]) if order else g

    out = {
        "Weekday": agg("Weekday", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]),
        "Days to expiry": agg("Days to expiry"),
        "Year": agg("Year"),
        "Month": agg("Month"),
    }
    from fnolab.reference import rules

    ev = rules.events()
    labels = first["entry"].dt.date.map(lambda d: ev.get(d, "Normal day"))
    if (labels != "Normal day").any():
        first["Event"] = labels
        out["Event day"] = agg("Event")
    out["Exit reason"] = t.groupby("exit_reason")["net_pnl"].agg(Legs="count", Net="sum", Average="mean")
    return out
