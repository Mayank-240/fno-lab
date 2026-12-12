"""Price-based analysis of one stock, plus its F&O picture when it has one."""
from __future__ import annotations

from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from fnolab import config
from fnolab.analysis import prices
from fnolab.options import bs

WINDOWS = {"1 month": 21, "3 months": 63, "6 months": 126, "1 year": 252, "3 years": 756}


def _fo() -> str:
    return f"read_parquet('{config.EOD_DIR}/fo/*.parquet')"


def have_fo() -> bool:
    return any((config.EOD_DIR / "fo").glob("*.parquet"))


def trailing_returns(adj: pd.Series) -> dict[str, float | None]:
    out = {}
    for name, n in WINDOWS.items():
        out[name] = float(adj.iloc[-1] / adj.iloc[-1 - n] - 1) * 100 if len(adj) > n else None
    return out


def max_drawdown(adj: pd.Series) -> tuple[float, pd.Series]:
    dd = adj / adj.cummax() - 1
    return float(dd.min()) * 100, dd * 100


def beta_and_corr(ret: pd.Series, bench: pd.Series, n: int = 252) -> tuple[float | None, float | None]:
    j = pd.concat([ret, bench], axis=1, join="inner").dropna().iloc[-n:]
    if len(j) < 60:
        return None, None
    cov = np.cov(j.iloc[:, 0], j.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1]), float(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1])


def snapshot(symbol: str) -> dict:
    h = prices.history(symbol)
    if h.empty:
        return {}
    h = h.set_index("d")
    adj, ret = h["adj_c"], h["ret"]
    bench = prices.index_history("Nifty 50").set_index("d")
    beta, corr = beta_and_corr(ret, bench["ret"])
    dd_min, dd = max_drawdown(adj)
    last = float(adj.iloc[-1])
    yr = adj.iloc[-252:]
    sec = prices.sectors()
    row = sec[sec["symbol"] == symbol]
    out = {
        "symbol": symbol,
        "company": row["company"].iloc[0] if len(row) else None,
        "sector": row["sector"].iloc[0] if len(row) else None,
        "as_of": h.index[-1],
        "close": float(h["c"].iloc[-1]),
        "history_days": len(h),
        "returns": trailing_returns(adj),
        "bench_returns": trailing_returns(bench["c"]),
        "vol_1y": float(ret.iloc[-252:].std() * np.sqrt(252) * 100),
        "bench_vol_1y": float(bench["ret"].iloc[-252:].std() * np.sqrt(252) * 100),
        "beta_1y": beta,
        "corr_1y": corr,
        "max_drawdown": dd_min,
        "current_drawdown": float(dd.iloc[-1]),
        "dma50": float(adj.iloc[-50:].mean()) if len(adj) >= 50 else None,
        "dma200": float(adj.iloc[-200:].mean()) if len(adj) >= 200 else None,
        "high_52w": float(yr.max()),
        "low_52w": float(yr.min()),
        "range_pos_52w": float((last - yr.min()) / (yr.max() - yr.min()) * 100) if yr.max() > yr.min() else None,
        "avg_turnover_cr": float(h["turnover"].iloc[-20:].mean() / 1e7),
        "actions": h.loc[h["action_factor"] != 1, ["action_factor"]].reset_index(),
        "suspicious": prices.suspicious_gaps(h.reset_index()),
    }
    out["observations"] = observations(out)
    return out


def observations(s: dict) -> list[tuple[str, str, str]]:
    """(level, headline, rule). level is good / watch / risk / info."""
    obs = []
    r, b = s["returns"], s["bench_returns"]
    if r.get("1 year") is not None and b.get("1 year") is not None:
        diff = r["1 year"] - b["1 year"]
        lvl = "good" if diff > 5 else "risk" if diff < -10 else "info"
        obs.append((lvl, f"1-year return {r['1 year']:+.1f}% vs Nifty 50 {b['1 year']:+.1f}% ({diff:+.1f} points)",
                    "good if more than 5 points ahead, risk if more than 10 behind"))
    if s["dma200"]:
        above = s["close"] >= s["dma200"]
        obs.append(("good" if above else "watch",
                    f"Price is {'above' if above else 'below'} its 200-day average ({s['dma200']:,.1f})",
                    "trend filter: above = uptrend, below = downtrend"))
    if s["dma50"] and s["dma200"]:
        obs.append(("good" if s["dma50"] > s["dma200"] else "watch",
                    f"50-day average is {'above' if s['dma50'] > s['dma200'] else 'below'} the 200-day average",
                    "medium-term trend direction"))
    ratio = s["vol_1y"] / s["bench_vol_1y"] if s["bench_vol_1y"] else None
    if ratio:
        lvl = "risk" if ratio > 2.5 else "watch" if ratio > 1.8 else "info"
        obs.append((lvl, f"Volatility {s['vol_1y']:.0f}% a year, {ratio:.1f}x the Nifty 50",
                    "watch above 1.8x, risk above 2.5x"))
    if s["beta_1y"] is not None:
        lvl = "watch" if s["beta_1y"] > 1.4 else "info"
        obs.append((lvl, f"Beta {s['beta_1y']:.2f} against Nifty 50 over one year", "watch above 1.4"))
    if s["current_drawdown"] < -30:
        obs.append(("risk", f"Down {abs(s['current_drawdown']):.0f}% from its peak in this data", "risk beyond -30%"))
    elif s["current_drawdown"] < -15:
        obs.append(("watch", f"Down {abs(s['current_drawdown']):.0f}% from its peak in this data", "watch beyond -15%"))
    if s["avg_turnover_cr"] < 1:
        obs.append(("risk", f"Thin trading: about Rs {s['avg_turnover_cr']:.2f} crore a day", "risk below Rs 1 crore"))
    elif s["avg_turnover_cr"] < 10:
        obs.append(("watch", f"Modest liquidity: about Rs {s['avg_turnover_cr']:.1f} crore a day", "watch below Rs 10 crore"))
    if len(s["suspicious"]):
        obs.append(("watch", f"{len(s['suspicious'])} large overnight gap(s) could not be explained as a split or bonus",
                    "returns across those dates may be wrong; see the data notes below"))
    return obs


# ---------------------------------------------------------------- F&O


@lru_cache(maxsize=1)
def fo_symbols() -> set[str]:
    if not have_fo():
        return set()
    rows = duckdb.connect().execute(
        f"SELECT DISTINCT symbol FROM {_fo()} WHERE d = (SELECT max(d) FROM {_fo()})").fetchall()
    return {r[0] for r in rows}


@lru_cache(maxsize=64)
def fo_history(symbol: str) -> pd.DataFrame:
    """Per day: near-month future, total futures OI, put/call OI, ATM implied vol."""
    con = duckdb.connect()
    fut = con.execute(
        f"""SELECT d, sum(oi) fut_oi, arg_min(settle, expiry) fut_px, min(expiry) near_expiry,
                   any_value(underlying) spot, any_value(lot) lot
            FROM {_fo()} WHERE symbol = ? AND kind IN ('STF','IDF') AND expiry >= d GROUP BY d ORDER BY d""", [symbol]).df()
    if fut.empty:
        return fut
    opt = con.execute(
        f"""SELECT d, expiry, strike, cp, settle, oi, volume FROM {_fo()}
            WHERE symbol = ? AND kind IN ('STO','IDO') AND expiry >= d""", [symbol]).df()
    pcr = opt.groupby(["d", "cp"])["oi"].sum().unstack("cp")
    fut = fut.set_index("d")
    fut["put_oi"], fut["call_oi"] = pcr.get("PE"), pcr.get("CE")
    fut["pcr"] = fut["put_oi"] / fut["call_oi"]
    # ATM IV on the nearest expiry with at least 5 days left: one strike a day, solved for all days at once
    near = opt[(opt["expiry"] - opt["d"]).dt.days >= 5]
    near = near[near["expiry"] == near.groupby("d")["expiry"].transform("min")]
    ce = near[near["cp"] == "CE"].drop_duplicates(["d", "strike"])[["d", "expiry", "strike", "settle"]]
    pe = near[near["cp"] == "PE"].drop_duplicates(["d", "strike"])[["d", "strike", "settle"]]
    m = ce.merge(pe, on=["d", "strike"], suffixes=("_c", "_p"))
    m["spot"] = m["d"].map(fut["spot"])
    m = m[np.isfinite(m["spot"])]  # no underlying price that day (the index file has no row): leave IV unknown
    ivs = pd.Series(dtype=float)
    if len(m):
        m["dist"] = (m["strike"] - m["spot"]).abs()
        m = m.sort_values(["d", "dist", "strike"]).drop_duplicates("d")  # nearest strike; the lower one on a tie
        K = m["strike"].to_numpy(float)
        F = K + m["settle_c"].to_numpy(float) - m["settle_p"].to_numpy(float)
        T = ((m["expiry"] - m["d"]).dt.days.to_numpy(float) + 0.26) / 365
        both = np.vstack([bs.implied_vol(m["settle_c"].to_numpy(float), F, K, T, True),
                          bs.implied_vol(m["settle_p"].to_numpy(float), F, K, T, False)])
        ok = np.isfinite(both).any(axis=0)  # neither side solvable on some days: leave the day out
        with np.errstate(invalid="ignore"):
            ivs = pd.Series(np.nanmean(both[:, ok], axis=0) * 100, index=m["d"].to_numpy()[ok]) if ok.any() else ivs
    fut["atm_iv"] = ivs
    return fut.reset_index()


def option_chain(symbol: str, on=None) -> tuple[pd.DataFrame, dict]:
    """Chain for the nearest expiry on the latest (or given) day, with IV."""
    con = duckdb.connect()
    on = on or con.execute(f"SELECT max(d) FROM {_fo()} WHERE symbol = ?", [symbol]).fetchone()[0]
    g = con.execute(
        f"""SELECT expiry, strike, cp, settle, oi, chg_oi, volume, underlying, lot FROM {_fo()}
            WHERE symbol = ? AND d = ? AND kind IN ('STO','IDO') AND expiry >= d""", [symbol, on]).df()
    if g.empty:
        return g, {}
    e = sorted(g["expiry"].unique())[0]
    g = g[g["expiry"] == e]
    spot = float(g["underlying"].iloc[0])
    ce, pe = g[g["cp"] == "CE"].set_index("strike"), g[g["cp"] == "PE"].set_index("strike")
    ks = ce.index.intersection(pe.index).sort_values()
    k0 = ks[np.argmin(np.abs(ks.to_numpy() - spot))]
    F = float(k0 + ce.at[k0, "settle"] - pe.at[k0, "settle"])
    T = ((pd.Timestamp(e) - pd.Timestamp(on)).days + 0.26) / 365
    K = ks.to_numpy(float)
    out = pd.DataFrame({
        "Call OI": ce.loc[ks, "oi"].to_numpy(), "Call volume": ce.loc[ks, "volume"].to_numpy(),
        "Call IV %": bs.implied_vol(ce.loc[ks, "settle"].to_numpy(), F, K, T, True) * 100,
        "Call price": ce.loc[ks, "settle"].to_numpy(), "Strike": K,
        "Put price": pe.loc[ks, "settle"].to_numpy(),
        "Put IV %": bs.implied_vol(pe.loc[ks, "settle"].to_numpy(), F, K, T, False) * 100,
        "Put volume": pe.loc[ks, "volume"].to_numpy(), "Put OI": pe.loc[ks, "oi"].to_numpy(),
    })
    info = {"date": pd.Timestamp(on), "expiry": pd.Timestamp(e), "spot": spot, "forward": F,
            "lot": None if pd.isna(g["lot"].iloc[0]) else int(g["lot"].iloc[0]), "T": T}  # no lot size before 2024
    return out, info


def fo_summary(f: pd.DataFrame) -> dict:
    """Headline F&O numbers from fo_history(): IV percentile and the five-day OI/price pattern."""
    last = f.iloc[-1]
    iv = f["atm_iv"].dropna()
    out = {
        "lot": int(last["lot"]), "atm_iv": float(last["atm_iv"]), "pcr": float(last["pcr"]),
        "iv_percentile_1y": float((iv.iloc[-252:] < iv.iloc[-1]).mean() * 100) if len(iv) > 60 else None,
        "fut_oi_chg_5d": None, "fut_px_chg_5d": None, "buildup": None,
    }
    if len(f) > 6:
        oi = float(last["fut_oi"] / f["fut_oi"].iloc[-6] - 1) * 100
        px = float(last["fut_px"] / f["fut_px"].iloc[-6] - 1) * 100
        out["fut_oi_chg_5d"], out["fut_px_chg_5d"] = oi, px
        if abs(oi) > 3:
            out["buildup"] = {(True, True): "long build-up (price up, open interest up)",
                              (False, True): "short build-up (price down, open interest up)",
                              (True, False): "short covering (price up, open interest down)",
                              (False, False): "long unwinding (price down, open interest down)"}[(px > 0, oi > 0)]
    return out
