"""Portfolio review: valuation, concentration, risk, and rule-based findings.

Every finding states the rule that produced it. Nothing here is a buy or sell call.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from fnolab import config
from fnolab.analysis import prices, stock
from fnolab.options import bs

RULES = {
    "single_stock_watch": 15.0, "single_stock_risk": 25.0,
    "top5_watch": 60.0, "sector_watch": 35.0, "sector_risk": 50.0,
    "min_holdings": 8, "max_holdings": 30,
    "pair_corr": 0.80, "beta_high": 1.3, "beta_low": 0.7,
    "loser_pct": -30.0, "illiquid_days": 5.0, "outside_nifty500_watch": 30.0,
}

ALIASES = {
    "symbol": ["symbol", "instrument", "tradingsymbol", "trading symbol", "stock", "scrip", "ticker", "name"],
    "qty": ["qty", "qty.", "quantity", "quantity available", "total quantity", "shares", "units", "holding"],
    "avg_price": ["avg_price", "avg. cost", "avg cost", "average price", "avg price", "avg. price", "buy price",
                  "average cost", "cost", "avg"],
}


def read_holdings_file(file, name: str) -> pd.DataFrame:
    """Read a CSV/Excel holdings export, skipping any title rows above the real header."""
    if name.lower().endswith(".csv"):
        import csv
        import io

        data = file.read() if hasattr(file, "read") else open(file, "rb").read()
        text = data.decode("utf-8-sig", errors="replace") if isinstance(data, bytes) else data
        rows = list(csv.reader(io.StringIO(text)))  # title rows may have fewer cells than the table
        width = max((len(r) for r in rows), default=0)
        raw = pd.DataFrame([r + [None] * (width - len(r)) for r in rows], dtype=object).replace("", None)
    else:
        raw = pd.read_excel(file, header=None, dtype=str)
    want_s, want_q = set(ALIASES["symbol"]), set(ALIASES["qty"])
    for i in range(min(len(raw), 60)):
        cells = {str(c).lower().strip() for c in raw.iloc[i].dropna()}
        if cells & want_s and cells & want_q:
            df = raw.iloc[i + 1:].copy()
            df.columns = [str(c).strip() if pd.notna(c) else f"col{k}" for k, c in enumerate(raw.iloc[i])]
            return df.dropna(how="all").reset_index(drop=True)
    df = raw.iloc[1:].copy()  # no recognisable header: use the first row and let the user map columns
    df.columns = [str(c).strip() if pd.notna(c) else f"col{k}" for k, c in enumerate(raw.iloc[0])]
    return df.reset_index(drop=True)


def guess_columns(df: pd.DataFrame) -> dict[str, str | None]:
    low = {c.lower().strip(): c for c in df.columns}
    return {k: next((low[a] for a in v if a in low), None) for k, v in ALIASES.items()}


def normalise(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    out = pd.DataFrame({
        "symbol": df[mapping["symbol"]].astype(str).str.upper().str.strip().str.replace(r"-(EQ|BE|BZ)$", "", regex=True),
        "qty": pd.to_numeric(df[mapping["qty"]], errors="coerce"),
        "avg_price": pd.to_numeric(df[mapping["avg_price"]], errors="coerce") if mapping.get("avg_price") else np.nan,
    })
    out = out.dropna(subset=["qty"])
    out = out[out["qty"] != 0]
    w = out.assign(cost=out["qty"] * out["avg_price"]).groupby("symbol", as_index=False).agg(qty=("qty", "sum"), cost=("cost", "sum"))
    w["avg_price"] = w["cost"] / w["qty"]
    return w[["symbol", "qty", "avg_price"]]


def analyse(holdings: pd.DataFrame) -> dict:
    sec = prices.sectors().set_index("symbol")
    n50 = prices.nifty50()
    rows, unmatched = [], []
    for r in holdings.itertuples():
        h = prices.history(r.symbol)
        if h.empty:
            unmatched.append(r.symbol)
            continue
        adj = h["adj_c"]
        last = float(h["c"].iloc[-1])
        stale_days = (prices.index_history("Nifty 50")["d"].iloc[-1] - h["d"].iloc[-1]).days
        rows.append({
            "symbol": r.symbol, "qty": r.qty, "avg_price": r.avg_price, "close": last, "value": last * r.qty,
            "pnl_pct": (last / r.avg_price - 1) * 100 if r.avg_price and r.avg_price > 0 else np.nan,
            "sector": sec["sector"].get(r.symbol, "Not in Nifty 500"),
            "in_nifty500": r.symbol in sec.index, "in_nifty50": r.symbol in n50,
            "ret_1y": float(adj.iloc[-1] / adj.iloc[-253] - 1) * 100 if len(adj) > 253 else np.nan,
            "vol_1y": float(h["ret"].iloc[-252:].std() * np.sqrt(252) * 100),
            "below_200dma": bool(len(adj) >= 200 and adj.iloc[-1] < adj.iloc[-200:].mean()),
            "avg_turnover": float(h["turnover"].iloc[-20:].mean()),
            "stale_days": stale_days,
        })
    t = pd.DataFrame(rows)
    if t.empty:
        return {"table": t, "unmatched": unmatched, "findings": [("risk", "No holding matched NSE data", "check the symbol column")]}
    total = t["value"].sum()
    t["weight"] = t["value"] / total * 100
    t["days_to_exit"] = t["value"] / (0.10 * t["avg_turnover"]).replace(0, np.nan)
    t = t.sort_values("weight", ascending=False).reset_index(drop=True)

    R = prices.returns_matrix(t["symbol"].tolist(), 756)
    w = t.set_index("symbol")["weight"] / 100
    bench = prices.index_history("Nifty 50").set_index("d")
    Rf = R.fillna(0.0)  # a stock with no history that day contributes nothing
    port = (Rf * w.reindex(R.columns)).sum(axis=1)
    j = pd.concat([port.rename("p"), bench["ret"].rename("b")], axis=1, join="inner").dropna()
    y = j.iloc[-252:]
    beta = float(np.cov(y["p"], y["b"])[0, 1] / y["b"].var()) if len(y) > 60 else None
    curve = (1 + j).cumprod()
    dd = curve["p"] / curve["p"].cummax() - 1
    corr = R.iloc[-252:].corr(min_periods=120)
    pairs = []
    cols = list(corr.columns)
    for a in range(len(cols)):
        for b in range(a + 1, len(cols)):
            v = corr.iat[a, b]
            if np.isfinite(v):
                pairs.append((cols[a], cols[b], float(v)))
    pairs.sort(key=lambda x: -x[2])
    hhi = float((w ** 2).sum())
    sector = t.groupby("sector")["weight"].sum().sort_values(ascending=False)
    res = {
        "table": t, "unmatched": unmatched, "total_value": float(total),
        "total_cost": float((t["qty"] * t["avg_price"]).sum()) if t["avg_price"].notna().all() else None,
        "sector": sector, "beta": beta,
        "vol_1y": float(y["p"].std() * np.sqrt(252) * 100) if len(y) > 60 else None,
        "bench_vol_1y": float(y["b"].std() * np.sqrt(252) * 100) if len(y) > 60 else None,
        "ret_1y": float((1 + y["p"]).prod() - 1) * 100 if len(y) > 60 else None,
        "bench_ret_1y": float((1 + y["b"]).prod() - 1) * 100 if len(y) > 60 else None,
        "max_drawdown": float(dd.min()) * 100 if len(dd) else None,
        "bench_max_drawdown": float((curve["b"] / curve["b"].cummax() - 1).min()) * 100 if len(dd) else None,
        "curve": curve, "corr": corr, "pairs": pairs, "effective_n": 1 / hhi if hhi else None,
        "as_of": prices.index_history("Nifty 50")["d"].iloc[-1],
    }
    res["findings"] = findings(res)
    return res


def findings(r: dict) -> list[tuple[str, str, str]]:
    t, f, R = r["table"], [], RULES
    top = t.iloc[0]
    if top["weight"] >= R["single_stock_risk"]:
        f.append(("risk", f"{top['symbol']} alone is {top['weight']:.0f}% of the portfolio", f"risk at {R['single_stock_risk']:.0f}% or more in one stock"))
    elif top["weight"] >= R["single_stock_watch"]:
        f.append(("watch", f"{top['symbol']} is {top['weight']:.0f}% of the portfolio", f"watch at {R['single_stock_watch']:.0f}% or more in one stock"))
    else:
        f.append(("good", f"No single stock above {R['single_stock_watch']:.0f}% (largest: {top['symbol']} {top['weight']:.0f}%)", "single-stock concentration"))
    top5 = t["weight"].head(5).sum()
    if len(t) > 5 and top5 >= R["top5_watch"]:
        f.append(("watch", f"Top five holdings are {top5:.0f}% of the portfolio", f"watch at {R['top5_watch']:.0f}% or more"))
    n = len(t)
    if n < R["min_holdings"]:
        f.append(("watch", f"Only {n} holdings; effective number by weight is {r['effective_n']:.1f}", f"watch below {R['min_holdings']} holdings"))
    elif n > R["max_holdings"]:
        f.append(("watch", f"{n} holdings; small positions barely move the result but still need tracking", f"watch above {R['max_holdings']} holdings"))
    else:
        f.append(("good", f"{n} holdings, effective number by weight {r['effective_n']:.1f}", f"between {R['min_holdings']} and {R['max_holdings']} holdings"))
    s = r["sector"]
    known = s.drop("Not in Nifty 500", errors="ignore")
    if len(known):
        if known.iloc[0] >= R["sector_risk"]:
            f.append(("risk", f"{known.index[0]} is {known.iloc[0]:.0f}% of the portfolio", f"risk at {R['sector_risk']:.0f}% or more in one sector"))
        elif known.iloc[0] >= R["sector_watch"]:
            f.append(("watch", f"{known.index[0]} is {known.iloc[0]:.0f}% of the portfolio", f"watch at {R['sector_watch']:.0f}% or more in one sector"))
        else:
            f.append(("good", f"Largest sector is {known.index[0]} at {known.iloc[0]:.0f}%", f"no sector above {R['sector_watch']:.0f}%"))
    out500 = float(s.get("Not in Nifty 500", 0))
    if out500 >= R["outside_nifty500_watch"]:
        f.append(("watch", f"{out500:.0f}% is in stocks outside the Nifty 500 (smaller companies, no sector data here)", f"watch at {R['outside_nifty500_watch']:.0f}% or more"))
    if r["beta"] is not None:
        if r["beta"] > R["beta_high"]:
            f.append(("watch", f"Portfolio beta {r['beta']:.2f}: it should move about {r['beta']:.1f}x the Nifty 50, both ways", f"watch above {R['beta_high']}"))
        else:
            f.append(("info", f"Portfolio beta {r['beta']:.2f} against the Nifty 50", f"watch above {R['beta_high']}"))
    if r["ret_1y"] is not None:
        d = r["ret_1y"] - r["bench_ret_1y"]
        f.append(("good" if d > 0 else "watch",
                  f"Today's mix would have returned {r['ret_1y']:+.1f}% over the past year vs Nifty 50 {r['bench_ret_1y']:+.1f}%",
                  "hindsight on current weights, not your actual return"))
    if r["max_drawdown"] is not None and r["bench_max_drawdown"] is not None:
        worse = r["max_drawdown"] < r["bench_max_drawdown"] * 1.3
        f.append(("watch" if worse else "info",
                  f"Worst fall of today's mix in the last three years: {r['max_drawdown']:.0f}% (Nifty 50: {r['bench_max_drawdown']:.0f}%)",
                  "watch if more than 1.3x the index's worst fall"))
    hot = [(a, b, v) for a, b, v in r["pairs"] if v >= R["pair_corr"]]
    if hot:
        f.append(("watch", f"{len(hot)} pair(s) move almost together, e.g. {hot[0][0]} and {hot[0][1]} ({hot[0][2]:.2f})", f"correlation of {R['pair_corr']} or more over one year"))
    below = t[t["below_200dma"]]
    if len(below):
        f.append(("watch" if below["weight"].sum() > 40 else "info",
                  f"{len(below)} holding(s), {below['weight'].sum():.0f}% by value, trade below their 200-day average",
                  "watch above 40% by value"))
    losers = t[t["pnl_pct"] <= R["loser_pct"]]
    if len(losers):
        f.append(("watch", f"{len(losers)} holding(s) are down {abs(R['loser_pct']):.0f}% or more on cost: {', '.join(losers['symbol'].head(5))}", "worth an explicit hold-or-exit decision"))
    slow = t[t["days_to_exit"] > R["illiquid_days"]]
    if len(slow):
        f.append(("risk", f"{len(slow)} holding(s) would take over {R['illiquid_days']:.0f} days to sell at 10% of daily turnover: {', '.join(slow['symbol'].head(5))}", "liquidity"))
    stale = t[t["stale_days"] > 7]
    if len(stale):
        f.append(("risk", f"No recent price for: {', '.join(stale['symbol'])} (suspended, delisted or renamed?)", "last trade more than 7 days before the latest session"))
    if r["unmatched"]:
        f.append(("risk", f"Not found in NSE data and left out: {', '.join(r['unmatched'])}", "check the symbol spelling"))
    order = {"risk": 0, "watch": 1, "good": 2, "info": 3}
    return sorted(f, key=lambda x: order[x[0]])


# ---------------------------------------------------------------- F&O positions


def fo_positions(pos: pd.DataFrame, shares: dict[str, float] | None = None) -> dict:
    """pos columns: symbol, expiry, strike, type (CE/PE/FUT), qty (signed units), avg_price.
    Marks each leg at the latest bhavcopy settle and computes payoff at the nearest expiry and Greeks."""
    con = duckdb.connect()
    src = f"read_parquet('{config.EOD_DIR}/fo/*.parquet')"
    on = con.execute(f"SELECT max(d) FROM {src}").fetchone()[0]
    out, missing = [], []
    for r in pos.itertuples():
        kind = "FUT" if r.type == "FUT" else "OPT"
        q = f"SELECT settle, underlying, lot FROM {src} WHERE d = ? AND symbol = ? AND expiry = ?"
        args = [on, r.symbol, pd.Timestamp(r.expiry)]
        if kind == "OPT":
            q += " AND strike = ? AND cp = ?"
            args += [float(r.strike), r.type]
        else:
            q += " AND kind IN ('STF','IDF')"
        hit = con.execute(q, args).fetchone()
        if not hit:
            missing.append(f"{r.symbol} {pd.Timestamp(r.expiry).date()} {'' if kind == 'FUT' else int(r.strike)} {r.type}")
            continue
        settle, spot, lot = float(hit[0]), float(hit[1]), int(hit[2])
        T = ((pd.Timestamp(r.expiry) - pd.Timestamp(on)).days + 0.26) / 365
        d = g = th = v = iv = 0.0
        if kind == "FUT":
            d = 1.0
        else:
            F = _forward(con, src, on, r.symbol, pd.Timestamp(r.expiry), spot)
            iv = float(bs.implied_vol(np.array([settle]), F, np.array([float(r.strike)]), T, r.type == "CE")[0])
            if np.isfinite(iv):
                d, g, th, v = (float(x[0]) for x in bs.greeks(F, np.array([float(r.strike)]), T, np.array([iv]), r.type == "CE"))
        out.append({"symbol": r.symbol, "expiry": pd.Timestamp(r.expiry), "strike": r.strike, "type": r.type, "qty": r.qty,
                    "avg_price": r.avg_price, "mark": settle, "spot": spot, "lot": lot,
                    "pnl": (settle - r.avg_price) * r.qty, "iv": iv * 100 if iv else np.nan,
                    "delta": d * r.qty, "gamma": g * r.qty, "theta": th * r.qty, "vega": v * r.qty})
    t = pd.DataFrame(out)
    payoffs = {}
    for sym, g in t.groupby("symbol") if len(t) else []:
        spot = g["spot"].iloc[0]
        xs = np.linspace(spot * 0.85, spot * 1.15, 241)
        pnl = np.zeros_like(xs)
        for r in g.itertuples():
            if r.type == "FUT":
                val = xs
            elif r.type == "CE":
                val = np.maximum(xs - r.strike, 0)
            else:
                val = np.maximum(r.strike - xs, 0)
            pnl += (val - r.avg_price) * r.qty
        held = (shares or {}).get(sym, 0)
        payoffs[sym] = {"x": xs, "fo": pnl, "with_shares": pnl + (xs - spot) * held, "spot": spot, "shares": held,
                        "mixed_expiries": g["expiry"].nunique() > 1}
    return {"table": t, "missing": missing, "payoffs": payoffs, "as_of": pd.Timestamp(on)}


def _forward(con, src, on, symbol, expiry, spot) -> float:
    g = con.execute(f"SELECT strike, cp, settle FROM {src} WHERE d = ? AND symbol = ? AND expiry = ? AND cp IN ('CE','PE')",
                    [on, symbol, expiry]).df()
    ce, pe = g[g["cp"] == "CE"].set_index("strike")["settle"], g[g["cp"] == "PE"].set_index("strike")["settle"]
    ks = ce.index.intersection(pe.index)
    if not len(ks):
        return spot
    k = ks[np.argmin(np.abs(ks.to_numpy() - spot))]
    return float(k + ce[k] - pe[k])
