"""What-if comparison and index-move stress test for a portfolio.

Stress is an approximation: each holding is assumed to move by its one-year beta
times the index move. Options and futures are repriced exactly (Black-76, implied
volatility unchanged) at the shocked underlying.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from fnolab import config
from fnolab.analysis import prices, stock
from fnolab.options import bs
from fnolab.portfolio import review

MOVES = [-20.0, -10.0, -5.0, 10.0]
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50"}

# finding "kind" from words in its rule, so before/after can be lined up
_KINDS = [("single_stock", ("one stock", "single-stock")), ("top5", ("60% or more",)), ("sector", ("one sector", "no sector above")),
          ("count", ("holdings",)), ("outside_nifty500", ("30% or more",)), ("beta", ("watch above 1.3",)),
          ("hindsight_return", ("hindsight",)), ("drawdown", ("worst fall",)), ("correlation", ("correlation",)),
          ("below_200dma", ("40% by value",)), ("losers", ("hold-or-exit",)), ("liquidity", ("liquidity",)),
          ("stale_price", ("7 days",)), ("unmatched", ("symbol spelling",))]


def _kind(f: tuple) -> str:
    rule = f[2]
    for key, words in _KINDS:
        if any(w in rule for w in words):
            return key
    return rule


def _beta(symbol: str) -> float | None:
    h = prices.history(symbol)
    if h.empty:
        return None
    bench = prices.index_history("Nifty 50").set_index("d")["ret"]
    b, _ = stock.beta_and_corr(h.set_index("d")["ret"], bench)
    return b


def stress(holdings: pd.DataFrame, positions: pd.DataFrame | None = None, moves: list[float] | None = None) -> dict:
    """holdings: symbol, qty, avg_price. positions: symbol, expiry, strike, type, qty, avg_price."""
    moves = moves or MOVES
    rows, assumed, unmatched = [], [], []
    for r in holdings.itertuples():
        h = prices.history(r.symbol)
        if h.empty:
            unmatched.append(r.symbol)
            continue
        b = _beta(r.symbol)
        if b is None:
            assumed.append(r.symbol)
        rows.append({"symbol": r.symbol, "value": float(h["c"].iloc[-1]) * r.qty, "beta": 1.0 if b is None else b, "beta_assumed": b is None})
    eq = pd.DataFrame(rows, columns=["symbol", "value", "beta", "beta_assumed"])
    value = float(eq["value"].sum())

    legs, missing, as_of = [], [], None
    if positions is not None and len(positions):
        fo = review.fo_positions(positions, dict(zip(holdings["symbol"], holdings["qty"])))
        missing, as_of = fo["missing"], fo["as_of"]
        con = duckdb.connect()
        src = f"read_parquet('{config.EOD_DIR}/fo/*.parquet')"
        for r in fo["table"].itertuples():
            is_index = r.symbol in INDEX_SYMBOLS
            b = 1.0 if is_index else _beta(r.symbol)
            if b is None:
                assumed.append(r.symbol)
                b = 1.0
            T = ((pd.Timestamp(r.expiry) - pd.Timestamp(as_of)).days + 0.26) / 365
            F = r.spot if r.type == "FUT" else review._forward(con, src, as_of, r.symbol, pd.Timestamp(r.expiry), r.spot)
            legs.append({"symbol": r.symbol, "expiry": pd.Timestamp(r.expiry), "strike": r.strike, "type": r.type, "qty": r.qty,
                         "mark": r.mark, "beta": b, "is_index": is_index, "F": F, "T": T, "iv": (r.iv or 0) / 100})

    def leg_change(l: dict, move: float) -> float:
        shock = move / 100 * l["beta"]
        if l["type"] == "FUT":
            return l["mark"] * shock * l["qty"]
        call, K = l["type"] == "CE", float(l["strike"])
        F1 = l["F"] * (1 + shock)
        if l["iv"] and np.isfinite(l["iv"]) and l["iv"] > 0:
            base = float(bs.price(l["F"], K, l["T"], l["iv"], call))
            new = float(bs.price(F1, K, l["T"], l["iv"], call))
        else:  # no usable implied volatility: move the intrinsic value only
            base = max(l["F"] - K, 0) if call else max(K - l["F"], 0)
            new = max(F1 - K, 0) if call else max(K - F1, 0)
        return (new - base) * l["qty"]

    scenarios = []
    for m in moves:
        e = float((eq["value"] * eq["beta"]).sum() * m / 100)
        f = float(sum(leg_change(l, m) for l in legs))
        scenarios.append({"move_pct": m, "equity_change": e, "fo_change": f, "total_change": e + f,
                          "total_pct_of_equity_value": (e + f) / value * 100 if value else None})
    for l in legs:
        l["changes"] = {str(m): leg_change(l, m) for m in moves}
    for row in rows:
        row["changes"] = {str(m): row["value"] * row["beta"] * m / 100 for m in moves}
    notes = ["Shares are moved by their one-year beta to the Nifty 50 times the index move. Real falls are not that tidy: "
             "correlations rise in a sell-off and single stocks can gap far more.",
             "Options and futures are repriced with Black-76 at the shocked price with implied volatility unchanged. "
             "In a real fall implied volatility usually rises, which helps long options and hurts short ones."]
    if assumed:
        notes.append("Too little history to measure beta, so 1.0 was assumed for: " + ", ".join(sorted(set(assumed))))
    return {"moves": moves, "equity_value": value, "scenarios": scenarios, "holdings": rows,
            "legs": [{k: v for k, v in l.items() if k not in ("F", "T")} for l in legs],
            "beta_assumed": sorted(set(assumed)), "unmatched": unmatched, "fo_missing": missing, "fo_as_of": as_of, "notes": notes}


def _headline(r: dict) -> dict:
    t = r["table"]
    if t.empty:
        return {"holdings": 0}
    sec = r["sector"].drop("Not in Nifty 500", errors="ignore")
    return {"value": r["total_value"], "holdings": int(len(t)), "beta": r["beta"], "vol_1y": r["vol_1y"],
            "hindsight_return_1y": r["ret_1y"], "hindsight_max_drawdown": r["max_drawdown"],
            "top_holding": t["symbol"].iloc[0], "top_weight": float(t["weight"].iloc[0]),
            "top_sector": sec.index[0] if len(sec) else None, "top_sector_weight": float(sec.iloc[0]) if len(sec) else None,
            "effective_n": r["effective_n"]}


def _side(holdings: pd.DataFrame, positions: pd.DataFrame | None) -> dict:
    if holdings.empty:
        r = {"table": pd.DataFrame(), "findings": [], "unmatched": []}
    else:
        r = review.analyse(holdings)
    out = {"headline": _headline(r), "findings": r["findings"], "unmatched": r["unmatched"]}
    have_pos = positions is not None and len(positions) > 0
    if not holdings.empty or have_pos:
        s = stress(holdings, positions if have_pos else None)
        out["stress"] = s["scenarios"]
        out["fo_missing"] = s["fo_missing"]
        out["fo_legs"] = len(s["legs"])
    else:
        out["stress"], out["fo_missing"], out["fo_legs"] = [], [], 0
    return out


def compare(before_h: pd.DataFrame, before_p: pd.DataFrame | None, after_h: pd.DataFrame, after_p: pd.DataFrame | None) -> dict:
    a, b = _side(before_h, before_p), _side(after_h, after_p)
    fa, fb = {_kind(f): f for f in a["findings"]}, {_kind(f): f for f in b["findings"]}
    as_dict = lambda f: {"level": f[0], "headline": f[1], "rule": f[2]}
    changes = []
    for k in list(dict.fromkeys(list(fa) + list(fb))):
        x, y = fa.get(k), fb.get(k)
        if x and y and (x[0] != y[0] or x[1] != y[1]):
            changes.append({"kind": k, "change": "level" if x[0] != y[0] else "numbers", "before": as_dict(x), "after": as_dict(y)})
        elif x and not y:
            changes.append({"kind": k, "change": "removed", "before": as_dict(x), "after": None})
        elif y and not x:
            changes.append({"kind": k, "change": "added", "before": None, "after": as_dict(y)})
    order = {"level": 0, "added": 1, "removed": 2, "numbers": 3}
    changes.sort(key=lambda c: order[c["change"]])
    num = ("value", "beta", "vol_1y", "top_weight", "top_sector_weight", "hindsight_max_drawdown", "hindsight_return_1y", "effective_n", "holdings")
    deltas = {k: (b["headline"].get(k) - a["headline"].get(k)) if isinstance(a["headline"].get(k), (int, float)) and isinstance(b["headline"].get(k), (int, float)) else None
              for k in num}
    counts = lambda s: {lvl: sum(1 for f in s["findings"] if f[0] == lvl) for lvl in ("risk", "watch", "good")}
    for s in (a, b):
        s["level_counts"] = counts(s)
        s["findings"] = [as_dict(f) for f in s["findings"]]
    return {"before": a, "after": b, "deltas": deltas, "changes": changes}
