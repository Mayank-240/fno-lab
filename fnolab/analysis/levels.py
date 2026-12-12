"""Option-chain levels for display: put/call ratios, max pain and open-interest walls for the nearest expiry.

These are descriptions of where open interest sits, not signals and not forecasts. `compute()` is the pure
arithmetic on a chain DataFrame; `levels()` fetches the chain from the daily F&O parquet and calls it.

Open interest in the F&O file is in shares (multiples of the lot size); it is converted to lots only for the
small-open-interest caveat.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from fnolab.analysis import stock

N_WALLS = 3
BAND_PCT = 15.0          # by_strike keeps strikes within this % of spot
SMALL_OI_LOTS = 5000     # calls + puts for the expiry, in lots; below this the levels rest on few contracts

MAX_PAIN_NOTE = ("Max pain is the strike at which option holders, taken together, would collect the least at expiry "
                 "(where option sellers lose least). It describes where open interest sits today; it is not a "
                 "forecast of where the price will settle.")


def _num(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def _ratio(a: float, b: float) -> float | None:
    return float(a / b) if b > 0 else None


def max_pain(strikes: np.ndarray, call_oi: np.ndarray, put_oi: np.ndarray, spot: float | None = None) -> float:
    """The listed strike S minimising sum(call_oi * max(S - K, 0) + put_oi * max(K - S, 0)) over all strikes K.
    Ties go to the strike nearest spot (if given), then the lower strike."""
    K = np.asarray(strikes, float)
    c, p = np.asarray(call_oi, float), np.asarray(put_oi, float)
    S = K[:, None]
    pain = (c[None, :] * np.maximum(S - K[None, :], 0) + p[None, :] * np.maximum(K[None, :] - S, 0)).sum(axis=1)
    best = np.flatnonzero(np.isclose(pain, pain.min(), rtol=1e-12, atol=0))
    if spot is not None and len(best) > 1:
        d = np.abs(K[best] - spot)
        best = best[d == d.min()]
    return float(K[best].min())


def _walls(side: pd.DataFrame, spot: float) -> list[dict]:
    """Up to N_WALLS strikes with the most OI; ties go to the strike nearer spot."""
    side = side[side["oi"] > 0].assign(dist=lambda x: (x["strike"] - spot).abs())
    side = side.sort_values(["oi", "dist"], ascending=[False, True]).head(N_WALLS)
    return [{"strike": float(r.strike), "oi": float(r.oi), "oi_change": float(r.chg_oi),
             "distance_pct": float((r.strike / spot - 1) * 100)} for r in side.itertuples()]


def compute(chain: pd.DataFrame, spot: float, lot: int) -> dict:
    """Levels from one expiry's chain: columns strike, cp ('CE'/'PE'), oi, chg_oi, volume (one row per strike and
    side; duplicates are summed). Every listed strike counts, whether or not the other side is quoted."""
    g = chain.groupby(["strike", "cp"])[["oi", "chg_oi", "volume"]].sum(min_count=1).fillna(0).unstack("cp", fill_value=0)
    wide = pd.DataFrame(index=g.index)
    for col in ("oi", "chg_oi", "volume"):
        for cp in ("CE", "PE"):
            wide[f"{col}_{cp}"] = g[(col, cp)] if (col, cp) in g.columns else 0.0
    wide = wide.sort_index().astype(float)
    K = wide.index.to_numpy(float)
    call_oi, put_oi = wide["oi_CE"].sum(), wide["oi_PE"].sum()
    calls = pd.DataFrame({"strike": K, "oi": wide["oi_CE"].to_numpy(), "chg_oi": wide["chg_oi_CE"].to_numpy()})
    puts = pd.DataFrame({"strike": K, "oi": wide["oi_PE"].to_numpy(), "chg_oi": wide["chg_oi_PE"].to_numpy()})
    band = wide[(K >= spot * (1 - BAND_PCT / 100)) & (K <= spot * (1 + BAND_PCT / 100))]
    total_lots = (call_oi + put_oi) / lot if lot else np.nan
    notes = [MAX_PAIN_NOTE]
    if np.isfinite(total_lots) and total_lots < SMALL_OI_LOTS:
        notes.append(f"Open interest for this expiry is small ({total_lots:,.0f} lots of calls and puts together, "
                     f"under {SMALL_OI_LOTS:,}), so a few positions can move these levels a lot.")
    if call_oi + put_oi == 0:
        notes.append("No open interest is recorded for this expiry, so max pain is not meaningful.")
    return {
        "spot": float(spot), "lot": int(lot),
        "pcr_oi": _ratio(put_oi, call_oi),
        "pcr_volume": _ratio(wide["volume_PE"].sum(), wide["volume_CE"].sum()),
        "total_oi_lots": _num(total_lots),
        "max_pain": max_pain(K, wide["oi_CE"].to_numpy(), wide["oi_PE"].to_numpy(), spot) if len(K) else None,
        "call_walls": _walls(calls[calls["strike"] >= spot], spot),
        "put_walls": _walls(puts[puts["strike"] <= spot], spot),
        "by_strike": [{"strike": float(r.Index), "call_oi": float(r.oi_CE), "put_oi": float(r.oi_PE),
                       "call_oi_change": float(r.chg_oi_CE), "put_oi_change": float(r.chg_oi_PE)}
                      for r in band.itertuples()],
        "notes": notes,
    }


def levels(symbol: str, on=None) -> dict | None:
    """Levels for the nearest expiry (same rule as stock.option_chain) on the latest or given day.
    None when there is no F&O data or the symbol has no options that day."""
    if not stock.have_fo():
        return None
    con = duckdb.connect()
    if on is None:
        on = con.execute(f"SELECT max(d) FROM {stock._fo()} WHERE symbol = ?", [symbol]).fetchone()[0]
        if on is None:
            return None
    on = pd.Timestamp(on).date()
    g = con.execute(
        f"""SELECT expiry, strike, cp, oi, chg_oi, volume, underlying, lot FROM {stock._fo()}
            WHERE symbol = ? AND d = ? AND kind IN ('STO','IDO') AND expiry >= d""", [symbol, on]).df()
    if g.empty:
        return None
    e = sorted(g["expiry"].unique())[0]
    g = g[g["expiry"] == e]
    if g["underlying"].isna().all() or g["lot"].isna().all():  # the pre-2024 daily file has no lot size
        return None
    spot = float(g["underlying"].dropna().iloc[0])
    lot = int(g["lot"].dropna().iloc[0])
    out = compute(g[["strike", "cp", "oi", "chg_oi", "volume"]], spot, lot)
    return {"symbol": symbol, "date": pd.Timestamp(on), "expiry": pd.Timestamp(e), **out}
