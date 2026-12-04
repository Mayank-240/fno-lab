"""Rule-based sanity checks on a backtest result and on a parameter sweep.

Each finding is {level, headline, rule}; level is risk / watch / good / info.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fnolab.fmt import inr, num

ORDER = {"risk": 0, "watch": 1, "good": 2, "info": 3}


def _f(level: str, headline: str, rule: str) -> dict:
    return {"level": level, "headline": headline, "rule": rule}


def split_date(daily: pd.DataFrame):
    """Sessions before this date are the 'earlier' 70%, the rest the 'later' 30%."""
    return daily["date"].iloc[int(len(daily) * 0.7)] if len(daily) else None


def trust_checks(summary: dict, trades: pd.DataFrame, daily: pd.DataFrame, warnings: dict) -> list[dict]:
    s, d, out = summary, daily, []
    n = s.get("trades", 0)
    rule = "risk below 30 trades, watch below 100"
    if n < 30:
        out.append(_f("risk", f"Only {n} trades: far too few to tell skill from luck", rule))
    elif n < 100:
        out.append(_f("watch", f"{n} trades: a thin sample", rule))
    else:
        out.append(_f("good", f"{n:,} trades in the sample", rule))
    if s.get("gross_pnl") is not None and s.get("total_costs"):
        share = s["total_costs"] / abs(s["gross_pnl"]) * 100 if s["gross_pnl"] else float("inf")
        lvl = "risk" if share > 60 else "watch" if share > 30 else "good"
        shown = f"{share:.0f}%" if np.isfinite(share) else "all"
        out.append(_f(lvl, f"Costs and taxes take {shown} of the gross result ({inr(s['total_costs'])})",
                      "watch above 30%, risk above 60%: the edge then depends on the cost and slippage assumptions"))
    if len(d) and s.get("net_pnl", 0) > 0:
        top = d["pnl"].nlargest(5).sum() / s["net_pnl"] * 100
        lvl = "risk" if top > 80 else "watch" if top > 50 else "good"
        out.append(_f(lvl, f"The five best days produce {top:.0f}% of the net profit", "watch above 50%, risk above 80%"))
    if s.get("stale_fill_pct") is not None:
        lvl = "risk" if s["stale_fill_pct"] > 10 else "watch" if s["stale_fill_pct"] > 3 else "good"
        out.append(_f(lvl, f"{s['stale_fill_pct']:.1f}% of legs were filled in a minute with no trade in that contract",
                      "those fills use the last traded price and may not have been achievable; watch above 3%, risk above 10%"))
    if s.get("fallback_lot_pct"):
        out.append(_f("watch", f"{s['fallback_lot_pct']:.0f}% of legs use a fallback lot size, not the exchange file",
                      "rupee P&L for those legs depends on reference/lots.yaml; points P&L does not"))
    sd = split_date(d)
    if sd is not None:
        a, b = d[d["date"] < sd]["pnl"], d[d["date"] >= sd]["pnl"]
        if len(a) > 20 and len(b) > 20:
            ma, mb = a.mean(), b.mean()
            if ma > 0 and mb <= 0:
                out.append(_f("risk", f"Profitable before {sd:%d %b %Y} ({inr(ma)}/day) but not after ({inr(mb)}/day)",
                              "the later 30% of sessions should hold up if the edge is real"))
            elif ma > 0 and mb < 0.5 * ma:
                out.append(_f("watch", f"Average day fell from {inr(ma)} to {inr(mb)} after {sd:%d %b %Y}",
                              "watch if the later 30% of sessions earns under half the earlier 70%"))
            else:
                out.append(_f("info", f"Average day {inr(ma)} before {sd:%d %b %Y}, {inr(mb)} after",
                              "earlier 70% of sessions vs later 30%"))
    for k, v in (warnings or {}).items():
        out.append(_f("watch", f"{k}: {v} time(s)", "engine warning"))
    return sorted(out, key=lambda x: ORDER[x["level"]])


def sweep_findings(df: pd.DataFrame, keys: list[str], metric: str) -> list[dict]:
    if metric not in df.columns or df.empty:
        return []
    if len(keys) == 2:
        z = df.pivot(index=keys[1], columns=keys[0], values=metric).values.astype(float)
        bi = np.unravel_index(np.nanargmax(z), z.shape)
        nb = [z[i, j] for i in range(max(bi[0] - 1, 0), min(bi[0] + 2, z.shape[0]))
              for j in range(max(bi[1] - 1, 0), min(bi[1] + 2, z.shape[1])) if (i, j) != bi]
        vals = z
    else:
        vals = df[metric].values.astype(float)
        bi = int(np.nanargmax(vals))
        nb = [vals[i] for i in (bi - 1, bi + 1) if 0 <= i < len(vals)]
    nb = [v for v in nb if np.isfinite(v)]
    best = float(np.nanmax(vals))
    around = float(np.median(nb)) if nb else float("nan")
    out = []
    if np.isfinite(around) and best > 0 and around < 0.5 * best:
        out.append(_f("risk", f"The best setting ({num(best, 2)}) is an isolated peak: its neighbours' median is {num(around, 2)}",
                      "risk if neighbouring settings score under half the best; real edges usually sit on a plateau"))
    elif np.isfinite(around) and best > 0:
        out.append(_f("good", f"The best setting ({num(best, 2)}) has neighbours close to it (median {num(around, 2)})",
                      "neighbouring settings score at least half the best"))
    if metric in ("net_pnl", "return_over_max_drawdown", "sharpe_daily"):
        share = float((vals[np.isfinite(vals)] > 0).mean() * 100)
        out.append(_f("good" if share >= 70 else "watch" if share >= 40 else "risk",
                      f"{share:.0f}% of the settings tried are profitable", "good at 70% or more, risk under 40%"))
    out.append(_f("info", f"{len(df)} settings were tried on the same data; the best of them is flattered by selection",
                  "re-test the chosen setting on a period you did not sweep"))
    return out
