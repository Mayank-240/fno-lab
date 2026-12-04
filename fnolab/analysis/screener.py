"""Whole-market screener table, precomputed after each daily ingest.

One row per NSE stock that traded in the last ten days. Price columns come from the
cash-market bhavcopy (split/bonus adjusted by prices.adjust); F&O columns come from
the daily F&O file and are computed in bulk for every F&O name at once.
"""
from __future__ import annotations

import time

import duckdb
import numpy as np
import pandas as pd

from fnolab import config
from fnolab.analysis import prices, stock
from fnolab.options import bs

WINDOW_DAYS = 460  # calendar days loaded: enough for a 1-year return, a 200-day average and a 1-year IV percentile

COLUMNS = [
    {"key": "symbol", "label": "Symbol", "kind": "text"},
    {"key": "company", "label": "Company", "kind": "text"},
    {"key": "sector", "label": "Sector", "kind": "text"},
    {"key": "close", "label": "Close", "kind": "price"},
    {"key": "ret_1m", "label": "1 month %", "kind": "pct"},
    {"key": "ret_3m", "label": "3 months %", "kind": "pct"},
    {"key": "ret_6m", "label": "6 months %", "kind": "pct"},
    {"key": "ret_1y", "label": "1 year %", "kind": "pct"},
    {"key": "vol_1y", "label": "Volatility %", "kind": "num"},
    {"key": "beta_1y", "label": "Beta", "kind": "num"},
    {"key": "from_high_pct", "label": "From 52-week high %", "kind": "pct"},
    {"key": "above_200dma", "label": "Above 200-day average", "kind": "bool"},
    {"key": "turnover_cr", "label": "Daily turnover (Rs cr)", "kind": "num"},
    {"key": "fo", "label": "F&O", "kind": "bool"},
    {"key": "lot", "label": "Lot size", "kind": "int"},
    {"key": "atm_iv", "label": "ATM IV %", "kind": "num"},
    {"key": "iv_percentile_1y", "label": "IV percentile", "kind": "num"},
    {"key": "pcr", "label": "Put/call OI", "kind": "num"},
    {"key": "fut_oi_chg_5d", "label": "Futures OI 5d %", "kind": "pct"},
    {"key": "fut_px_chg_5d", "label": "Futures price 5d %", "kind": "pct"},
    {"key": "buildup", "label": "Build-up", "kind": "text"},
]


def path():
    return config.EOD_DIR / "screener.parquet"


def _price_table(con, since) -> pd.DataFrame:
    """Price-based columns for every recently traded stock."""
    cm = f"read_parquet('{config.EOD_DIR}/cm/*.parquet')"
    raw = con.execute(
        f"""SELECT symbol, d, arg_max(o, volume) o, arg_max(h, volume) h, arg_max(l, volume) l, arg_max(c, volume) c,
                   sum(volume) volume, sum(turnover) turnover
            FROM {cm} WHERE d >= ? GROUP BY symbol, d ORDER BY symbol, d""", [since]).df()
    live = set(prices.symbols())
    bench = prices.index_history("Nifty 50").set_index("d")["ret"]
    sec = prices.sectors().set_index("symbol")
    rows = []
    for sym, g in raw.groupby("symbol", sort=False):
        if sym not in live or len(g) < 2:
            continue
        h = prices.adjust(g.drop(columns="symbol"), sym)
        adj, ret = h["adj_c"].to_numpy(), h.set_index("d")["ret"]
        n = len(adj)

        def back(k: int):
            return float(adj[-1] / adj[-1 - k] - 1) * 100 if n > k else None

        beta, _ = stock.beta_and_corr(ret, bench)
        yr = adj[-252:]
        rows.append({
            "symbol": sym, "company": sec["company"].get(sym), "sector": sec["sector"].get(sym),
            "close": float(h["c"].iloc[-1]), "ret_1m": back(21), "ret_3m": back(63), "ret_6m": back(126), "ret_1y": back(252),
            "vol_1y": float(np.nanstd(ret.to_numpy()[-252:], ddof=1) * np.sqrt(252) * 100) if n > 20 else None,
            "beta_1y": beta, "from_high_pct": float(adj[-1] / yr.max() - 1) * 100,
            "above_200dma": bool(adj[-1] >= adj[-200:].mean()) if n >= 200 else None,
            "turnover_cr": float(h["turnover"].iloc[-20:].mean() / 1e7),
        })
    return pd.DataFrame(rows)


def fo_daily(con, since, symbols: list[str] | None = None) -> pd.DataFrame:
    """Per symbol and day: futures OI and price, put/call OI, lot, ATM implied vol.

    The same definitions as stock.fo_history, computed for every symbol in one pass.
    """
    fo = f"read_parquet('{config.EOD_DIR}/fo/*.parquet')"
    where, args = "", [since]
    if symbols:
        where = f" AND symbol IN ({','.join('?' * len(symbols))})"
        args += list(symbols)
    fut = con.execute(
        f"""SELECT symbol, d, sum(oi) fut_oi, arg_min(settle, expiry) fut_px, any_value(underlying) spot, any_value(lot) lot
            FROM {fo} WHERE d >= ? AND kind IN ('STF','IDF') AND expiry >= d{where} GROUP BY symbol, d""", args).df()
    oi = con.execute(
        f"""SELECT symbol, d, sum(CASE WHEN cp = 'PE' THEN oi END) put_oi, sum(CASE WHEN cp = 'CE' THEN oi END) call_oi
            FROM {fo} WHERE d >= ? AND kind IN ('STO','IDO') AND expiry >= d{where} GROUP BY symbol, d""", args).df()
    # nearest expiry at least 5 days out; strikes quoted on both sides
    atm = con.execute(
        f"""WITH o AS (SELECT symbol, d, expiry, strike, cp, settle FROM {fo}
                       WHERE d >= ? AND kind IN ('STO','IDO') AND date_diff('day', d, expiry) >= 5{where}),
                 e AS (SELECT symbol, d, min(expiry) expiry FROM o GROUP BY symbol, d)
            SELECT o.symbol, o.d, o.expiry, o.strike,
                   max(CASE WHEN cp = 'CE' THEN settle END) ce, max(CASE WHEN cp = 'PE' THEN settle END) pe
            FROM o JOIN e USING (symbol, d, expiry) GROUP BY ALL
            HAVING ce IS NOT NULL AND pe IS NOT NULL""", args).df()
    out = fut.merge(oi, on=["symbol", "d"], how="left")
    out["pcr"] = out["put_oi"] / out["call_oi"]
    if len(atm):
        atm = atm.merge(fut[["symbol", "d", "spot"]], on=["symbol", "d"])
        atm["dist"] = (atm["strike"] - atm["spot"]).abs()
        atm = atm.sort_values(["symbol", "d", "dist", "strike"]).drop_duplicates(["symbol", "d"])
        F = (atm["strike"] + atm["ce"] - atm["pe"]).to_numpy(float)
        K = atm["strike"].to_numpy(float)
        T = ((atm["expiry"] - atm["d"]).dt.days.to_numpy() + 0.26) / 365
        with np.errstate(invalid="ignore", divide="ignore"):
            ivc = bs.implied_vol(atm["ce"].to_numpy(float), F, K, T, True)
            ivp = bs.implied_vol(atm["pe"].to_numpy(float), F, K, T, False)
        both = np.vstack([ivc, ivp])
        cnt = np.isfinite(both).sum(axis=0)
        atm["atm_iv"] = np.where(cnt > 0, np.nansum(both, axis=0) / np.maximum(cnt, 1), np.nan) * 100
        out = out.merge(atm[["symbol", "d", "atm_iv", "expiry"]].rename(columns={"expiry": "near_expiry"}), on=["symbol", "d"], how="left")
    else:
        out["atm_iv"], out["near_expiry"] = np.nan, pd.NaT
    return out.sort_values(["symbol", "d"]).reset_index(drop=True)


def _fo_table(con, since) -> pd.DataFrame:
    daily = fo_daily(con, since)
    rows = []
    for sym, g in daily.groupby("symbol", sort=False):
        s = stock.fo_summary(g)  # one definition of IV percentile and build-up, shared with the stock page
        rows.append({"symbol": sym, "lot": s["lot"], "atm_iv": s["atm_iv"], "iv_percentile_1y": s["iv_percentile_1y"], "pcr": s["pcr"],
                     "fut_oi_chg_5d": s["fut_oi_chg_5d"], "fut_px_chg_5d": s["fut_px_chg_5d"],
                     "buildup": s["buildup"].split(" (")[0] if s["buildup"] else None})
    return pd.DataFrame(rows)


def build(log=print) -> dict:
    """Rebuild data/eod/screener.parquet. Returns {rows, fo_rows, as_of, seconds}."""
    if not prices.have_eod():
        raise RuntimeError("No NSE daily data yet. Run `uv run fnolab eod` first.")
    t0 = time.time()
    for fn in (prices.symbols, prices.sectors):  # the ingest may have just added a day
        fn.cache_clear()
    prices.index_history.cache_clear()
    con = duckdb.connect()
    as_of = con.execute(f"SELECT max(d) FROM read_parquet('{config.EOD_DIR}/cm/*.parquet')").fetchone()[0]
    since = pd.Timestamp(as_of) - pd.Timedelta(days=WINDOW_DAYS)
    table = _price_table(con, since)
    table["fo"] = False
    n_fo = 0
    if stock.have_fo():
        stock.fo_symbols.cache_clear()
        fo = _fo_table(con, since)
        table = table.merge(fo, on="symbol", how="left")
        table["fo"] = table["symbol"].isin(set(fo["symbol"]))
        n_fo = int(table["fo"].sum())
    for c in COLUMNS:
        if c["key"] not in table.columns:
            table[c["key"]] = None
    table = table[[c["key"] for c in COLUMNS]].sort_values("turnover_cr", ascending=False)
    table["as_of"] = pd.Timestamp(as_of)
    tmp = path().with_suffix(".tmp")
    table.to_parquet(tmp, index=False)
    tmp.replace(path())
    secs = round(time.time() - t0, 1)
    log(f"screener: {len(table):,} stocks ({n_fo} with F&O) as of {pd.Timestamp(as_of):%Y-%m-%d}, built in {secs}s")
    return {"rows": int(len(table)), "fo_rows": n_fo, "as_of": pd.Timestamp(as_of), "seconds": secs}


def load() -> tuple[pd.DataFrame, pd.Timestamp] | None:
    if not path().exists():
        return None
    df = pd.read_parquet(path())
    as_of = pd.Timestamp(df["as_of"].iloc[0]) if len(df) else None
    return df.drop(columns="as_of"), as_of


def is_stale() -> bool:
    """True when the daily data is newer than the table."""
    got = load()
    if got is None or not prices.have_eod():
        return got is None
    latest = duckdb.connect().execute(f"SELECT max(d) FROM read_parquet('{config.EOD_DIR}/cm/*.parquet')").fetchone()[0]
    return got[1] is None or pd.Timestamp(latest) > got[1]
