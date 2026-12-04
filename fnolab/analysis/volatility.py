"""Volatility tools for any NSE F&O symbol, from the daily F&O file.

Implied against realised volatility, the smile for one expiry, the term structure,
and what implied volatility did around scheduled events. Everything uses daily
settlement prices; the forward comes from put-call parity at the strike nearest spot.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from fnolab import config
from fnolab.analysis import prices, stock
from fnolab.options import bs
from fnolab.reference import rules

INDEX_NAMES = {"NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank", "FINNIFTY": "Nifty Financial Services",
               "MIDCPNIFTY": "Nifty Midcap Select", "NIFTYNXT50": "Nifty Next 50"}
RV_WINDOW = 20
RULES = {"rich_ratio": 1.3, "cheap_ratio": 0.9, "iv_pct_high": 80, "iv_pct_low": 20, "skew_steep_pts": 6.0,
         "inverted_pts": 1.5, "min_events": 5}


def _fo() -> str:
    return f"read_parquet('{config.EOD_DIR}/fo/*.parquet')"


def symbols() -> list[dict]:
    """Every symbol with F&O on the latest day, indices first."""
    fo = stock.fo_symbols()
    sec = prices.sectors().set_index("symbol")
    idx = [s for s in INDEX_NAMES if s in fo] + sorted(s for s in fo if s not in INDEX_NAMES and s not in sec.index and "NIFTY" in s)
    rest = sorted(s for s in fo if s not in idx)
    return [{"symbol": s, "name": INDEX_NAMES.get(s, s), "index": True} for s in idx] + \
           [{"symbol": s, "name": sec["company"].get(s) or s, "index": False} for s in rest]


def underlying_returns(symbol: str, fo_hist: pd.DataFrame) -> tuple[pd.Series, str]:
    """Daily returns of the underlying and where they came from."""
    if symbol in INDEX_NAMES:
        h = prices.index_history(INDEX_NAMES[symbol])
        if len(h):
            return h.set_index("d")["ret"], "NSE index closes"
    h = prices.history(symbol)
    if len(h):
        return h.set_index("d")["ret"], "split-adjusted cash-market closes"
    return fo_hist.set_index("d")["spot"].pct_change(), "underlying value in the F&O file (not split-adjusted)"


def history(symbol: str) -> tuple[pd.DataFrame, str]:
    """Per day: ATM implied vol, 20-day realised vol (both annualised %), their gap, underlying close and return."""
    f = stock.fo_history(symbol)
    if f.empty:
        return f, ""
    ret, source = underlying_returns(symbol, f)
    rv = (ret.rolling(RV_WINDOW).std() * np.sqrt(252) * 100).rename("rv")
    out = f[["d", "atm_iv", "spot"]].rename(columns={"atm_iv": "iv"}).set_index("d").join(rv).join(ret.rename("ret") * 100)
    out["spread"] = out["iv"] - out["rv"]
    return out.reset_index(), source


def _chain(symbol: str, on, expiry) -> pd.DataFrame:
    g = duckdb.connect().execute(
        f"""SELECT strike, cp, settle, oi, volume, underlying FROM {_fo()}
            WHERE symbol = ? AND d = ? AND expiry = ? AND kind IN ('STO','IDO')""", [symbol, on, expiry]).df()
    return g


def _atm(g: pd.DataFrame) -> tuple[float, float, float] | None:
    """(strike nearest spot quoted both sides, forward, spot)."""
    ce, pe = g[g["cp"] == "CE"].set_index("strike")["settle"], g[g["cp"] == "PE"].set_index("strike")["settle"]
    ks = ce.index.intersection(pe.index).sort_values()
    if not len(ks):
        return None
    spot = float(g["underlying"].iloc[0])
    k = float(ks[np.argmin(np.abs(ks.to_numpy() - spot))])
    return k, float(k + ce[k] - pe[k]), spot


def expiries(symbol: str, on=None) -> tuple[pd.Timestamp, list[pd.Timestamp]]:
    con = duckdb.connect()
    on = on or con.execute(f"SELECT max(d) FROM {_fo()} WHERE symbol = ?", [symbol]).fetchone()[0]
    rows = con.execute(f"""SELECT DISTINCT expiry FROM {_fo()} WHERE symbol = ? AND d = ? AND kind IN ('STO','IDO')
                           AND expiry > d ORDER BY 1""", [symbol, on]).fetchall()
    return pd.Timestamp(on), [pd.Timestamp(r[0]) for r in rows]


def smile(symbol: str, on, expiry) -> dict:
    """IV by strike for one expiry, from out-of-the-money options (puts below the forward, calls above)."""
    g = _chain(symbol, on, expiry)
    a = _atm(g) if len(g) else None
    if a is None:
        return {"points": [], "expiry": pd.Timestamp(expiry)}
    k0, F, spot = a
    T = ((pd.Timestamp(expiry) - pd.Timestamp(on)).days + 0.26) / 365
    live = g[(g["oi"] > 0) | (g["volume"] > 0)]
    otm = live[((live["cp"] == "PE") & (live["strike"] < F)) | ((live["cp"] == "CE") & (live["strike"] >= F))].sort_values("strike")
    K = otm["strike"].to_numpy(float)
    iv = bs.implied_vol(otm["settle"].to_numpy(float), F, K, T, (otm["cp"] == "CE").to_numpy()) * 100
    pts = pd.DataFrame({"strike": K, "moneyness_pct": (K / F - 1) * 100, "iv": iv, "side": otm["cp"].to_numpy(), "oi": otm["oi"].to_numpy(float)})
    pts = pts[np.isfinite(pts["iv"]) & (pts["moneyness_pct"].abs() <= 20)]

    def at(m: float):  # IV interpolated at a moneyness, only inside the quoted range
        x, y = pts["moneyness_pct"].to_numpy(), pts["iv"].to_numpy()
        return float(np.interp(m, x, y)) if len(x) >= 2 and x[0] <= m <= x[-1] else None

    put5, call5, atm_iv = at(-5.0), at(5.0), at(0.0)
    return {"points": pts, "expiry": pd.Timestamp(expiry), "forward": F, "spot": spot, "atm_strike": k0, "days": (pd.Timestamp(expiry) - pd.Timestamp(on)).days,
            "atm_iv": atm_iv, "put_5pct_iv": put5, "call_5pct_iv": call5,
            "skew_pts": (put5 - call5) if put5 is not None and call5 is not None else None}


def term_structure(symbol: str, on, exps: list) -> pd.DataFrame:
    """ATM implied vol for each expiry on one day."""
    rows = []
    for e in exps:
        g = _chain(symbol, on, e)
        a = _atm(g) if len(g) else None
        if a is None:
            continue
        k, F, _ = a
        days = (pd.Timestamp(e) - pd.Timestamp(on)).days
        T = (days + 0.26) / 365
        ce = float(g[(g["cp"] == "CE") & (g["strike"] == k)]["settle"].iloc[0])
        pe = float(g[(g["cp"] == "PE") & (g["strike"] == k)]["settle"].iloc[0])
        ivs = [bs.implied_vol(np.array([ce]), F, np.array([k]), T, True)[0], bs.implied_vol(np.array([pe]), F, np.array([k]), T, False)[0]]
        ivs = [v for v in ivs if np.isfinite(v)]
        traded = float(g[g["strike"] == k]["volume"].sum())
        if ivs and (traded > 0 or days <= 100):  # far expiries with no trade at the ATM strike carry stale settles
            rows.append({"expiry": pd.Timestamp(e), "days": days, "atm_iv": float(np.mean(ivs)) * 100, "atm_strike": k, "atm_volume": traded})
    return pd.DataFrame(rows)


def event_study(hist: pd.DataFrame) -> dict:
    """What implied vol and the underlying did around each scheduled event in the IV history."""
    h = hist.dropna(subset=["iv"]).reset_index(drop=True)
    if h.empty:
        return {"events": [], "by_type": [], "note": "No implied-volatility history."}
    days = h["d"].to_numpy()
    rows = []
    for ev_date, label in sorted(rules.events().items()):
        ts = np.datetime64(pd.Timestamp(ev_date))
        if ts < days[0] or ts > days[-1]:
            continue
        i = int(np.searchsorted(days, ts))  # the event day, or the first session after it
        if i < 1 or i >= len(h) or (pd.Timestamp(days[i]) - pd.Timestamp(ev_date)).days > 4:
            continue
        rows.append({
            "date": pd.Timestamp(ev_date), "session": pd.Timestamp(days[i]), "type": label,
            "iv_before": float(h["iv"].iloc[i - 1]), "iv_after": float(h["iv"].iloc[i]),
            "iv_change": float(h["iv"].iloc[i] - h["iv"].iloc[i - 1]),
            "iv_runup_5d": float(h["iv"].iloc[i - 1] - h["iv"].iloc[i - 6]) if i >= 6 else None,
            "move_pct": float(h["ret"].iloc[i]) if pd.notna(h["ret"].iloc[i]) else None,
            "next_day_move_pct": float(h["ret"].iloc[i + 1]) if i + 1 < len(h) and pd.notna(h["ret"].iloc[i + 1]) else None,
        })
    ev = pd.DataFrame(rows)
    by_type = []
    if len(ev):
        typical = float(h["ret"].abs().median())
        for label, g in ev.groupby("type"):
            by_type.append({"type": label, "events": int(len(g)), "avg_iv_runup_5d": float(g["iv_runup_5d"].mean()) if g["iv_runup_5d"].notna().any() else None,
                            "avg_iv_change": float(g["iv_change"].mean()), "avg_abs_move_pct": float(g["move_pct"].abs().mean()),
                            "avg_abs_next_day_move_pct": float(g["next_day_move_pct"].abs().mean()) if g["next_day_move_pct"].notna().any() else None,
                            "typical_abs_move_pct": typical, "enough": bool(len(g) >= RULES["min_events"])})
    listed = len(rules.events())
    if not len(ev):
        note = (f"None of the {listed} dates in reference/events.yaml fall inside this IV history "
                f"({pd.Timestamp(days[0]):%b %Y} onward).") if listed else "reference/events.yaml lists no events."
    elif not any(b["enough"] for b in by_type):
        note = (f"Only {len(ev)} event(s) fall inside this IV history, fewer than {RULES['min_events']} of any one type: "
                "the averages below are anecdotes, not evidence.")
    else:
        note = f"Types with fewer than {RULES['min_events']} events are too thin to rely on."
    return {"events": ev, "by_type": by_type, "note": note}


def findings(hist: pd.DataFrame, sm: dict, term: pd.DataFrame, ev: dict) -> list[dict]:
    out, R = [], RULES
    h = hist.dropna(subset=["iv"])
    if len(h):
        last = h.iloc[-1]
        if pd.notna(last["rv"]) and last["rv"] > 0:
            ratio = last["iv"] / last["rv"]
            lvl = "watch" if ratio >= R["rich_ratio"] or ratio <= R["cheap_ratio"] else "info"
            word = "rich" if ratio >= R["rich_ratio"] else "cheap" if ratio <= R["cheap_ratio"] else "in line"
            out.append((lvl, f"Implied volatility {last['iv']:.1f}% is {word} against {RV_WINDOW}-day realised {last['rv']:.1f}% ({ratio:.2f}x)",
                        f"rich at {R['rich_ratio']}x or more, cheap at {R['cheap_ratio']}x or less; realised looks back, implied looks ahead"))
        sp = h["spread"].dropna()
        if len(sp) > 60:
            pct = float((sp.iloc[-252:] < sp.iloc[-1]).mean() * 100)
            out.append(("info", f"The implied-minus-realised gap is {sp.iloc[-1]:+.1f} points, higher than on {pct:.0f}% of days in the past year (average {sp.iloc[-252:].mean():+.1f})",
                        "where today's gap sits in its own one-year range"))
        iv = h["iv"]
        if len(iv) > 60:
            ivp = float((iv.iloc[-252:] < iv.iloc[-1]).mean() * 100)
            lvl = "watch" if ivp >= R["iv_pct_high"] or ivp <= R["iv_pct_low"] else "info"
            out.append((lvl, f"Implied volatility is higher than on {ivp:.0f}% of days in the past year (range {iv.iloc[-252:].min():.1f}% to {iv.iloc[-252:].max():.1f}%)",
                        f"watch at {R['iv_pct_high']}% or more (options expensive by their own history) and {R['iv_pct_low']}% or less"))
    if sm.get("skew_pts") is not None:
        s = sm["skew_pts"]
        lvl = "watch" if s >= R["skew_steep_pts"] else "info"
        out.append((lvl, f"Puts 5% below the forward trade {s:+.1f} volatility points over calls 5% above ({sm['put_5pct_iv']:.1f}% vs {sm['call_5pct_iv']:.1f}%)",
                    f"watch at {R['skew_steep_pts']:.0f} points or more: downside protection is in demand"))
    elif sm.get("points") is not None and len(sm["points"]):
        out.append(("info", "Quoted strikes do not reach 5% either side of the forward, so no skew figure", "needs live strikes at -5% and +5%"))
    if len(term) >= 2:
        a, b = term.iloc[0], term.iloc[1]
        gap = a["atm_iv"] - b["atm_iv"]
        if gap >= R["inverted_pts"]:
            out.append(("watch", f"Near expiry ({a['days']} days) is priced {gap:.1f} points above the next ({b['days']} days): the curve is inverted",
                        f"watch at {R['inverted_pts']} points or more: the market expects a move soon"))
        else:
            out.append(("info", f"Term structure is {'flat' if abs(gap) < R['inverted_pts'] else 'upward'}: {a['atm_iv']:.1f}% at {a['days']} days, {b['atm_iv']:.1f}% at {b['days']} days",
                        f"inverted if the near expiry is {R['inverted_pts']} points or more above the next"))
    thin = [b for b in ev.get("by_type", []) if not b["enough"]]
    if thin:
        out.append(("info", "Event history is too short to rely on: " + ", ".join(f"{b['type']} ({b['events']})" for b in thin),
                    f"needs {R['min_events']} or more events of a type; the daily F&O file starts in 2024"))
    order = {"risk": 0, "watch": 1, "good": 2, "info": 3}
    return sorted(({"level": a, "headline": b, "rule": c} for a, b, c in out), key=lambda x: order[x["level"]])


def analyse(symbol: str, expiry: str | None = None) -> dict | None:
    symbol = symbol.upper()
    if not stock.have_fo() or symbol not in stock.fo_symbols():
        return None
    hist, source = history(symbol)
    if hist.empty:
        return None
    on, exps = expiries(symbol)
    chosen = pd.Timestamp(expiry) if expiry else next((e for e in exps if (e - on).days >= 5), exps[0] if exps else None)
    if chosen is None or chosen not in exps:
        raise ValueError("That expiry is not listed for this symbol on the latest day.")
    sm = smile(symbol, on, chosen)
    term = term_structure(symbol, on, exps)
    ev = event_study(hist)
    event_dates = {pd.Timestamp(r["session"]): r["type"] for r in ev["events"].to_dict("records")} if len(ev["events"]) else {}
    view = hist.iloc[-504:].copy()
    view["event"] = view["d"].map(event_dates)
    h = hist.dropna(subset=["iv"])
    last = h.iloc[-1] if len(h) else None
    summary = {
        "atm_iv": float(last["iv"]) if last is not None else None,
        "realised_vol": float(last["rv"]) if last is not None and pd.notna(last["rv"]) else None,
        "spread": float(last["spread"]) if last is not None and pd.notna(last["spread"]) else None,
        "iv_percentile_1y": float((h["iv"].iloc[-252:] < h["iv"].iloc[-1]).mean() * 100) if len(h) > 60 else None,
        "skew_pts": sm.get("skew_pts"), "spot": sm.get("spot"),
    }
    return {"symbol": symbol, "name": INDEX_NAMES.get(symbol, symbol), "as_of": on, "history_from": hist["d"].iloc[0],
            "realised_source": source, "rv_window": RV_WINDOW, "summary": summary, "history": view,
            "expiries": exps, "expiry": chosen, "smile": sm, "term": term, "events": ev,
            "findings": findings(hist, sm, term, ev), "rules": RULES}
