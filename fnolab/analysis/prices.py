"""Daily prices from the NSE bhavcopy store, adjusted for splits, bonuses and dividends.

Corporate actions come from NSE's own daily corporate-actions file (see
fnolab/data/actions.py) for every date that file covers. A listed split or bonus is
applied only if the price actually gapped by roughly that ratio on the ex-date, so a
postponed action cannot corrupt the series. Outside that coverage, and for gaps the
file does not explain, splits and bonuses are INFERRED from an overnight gap that
lands on a clean share ratio (inside the file's coverage only for 2:3 or deeper, since
the file is not complete but milder gaps there are usually genuine falls). Overrides in reference/corporate_actions.yaml win over
both. Demergers are named but not adjusted.

Two return series are kept:
  adj_c / ret       price only (splits and bonuses adjusted)
  adj_tr / tr_ret   total return (cash dividends reinvested on the ex-date)
"""
from __future__ import annotations

import json
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd
import yaml

from fnolab import config

# old shares / new shares for common splits and bonuses
RATIOS = sorted({1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 6, 1 / 8, 1 / 10, 1 / 20, 2 / 3, 2 / 5, 3 / 5, 3 / 4, 4 / 5, 5 / 6, 1 / 100})


def _cm() -> str:
    return f"read_parquet('{config.EOD_DIR}/cm/*.parquet')"


def _idx() -> str:
    return f"read_parquet('{config.EOD_DIR}/idx/*.parquet')"


def have_eod() -> bool:
    return any((config.EOD_DIR / "cm").glob("*.parquet"))


@lru_cache(maxsize=1)
def _overrides() -> dict:
    p = config.REFERENCE_DIR / "corporate_actions.yaml"
    return yaml.safe_load(p.read_text()) or {}


@lru_cache(maxsize=1)
def _actions() -> tuple[dict, pd.Timestamp | None, pd.Timestamp | None]:
    """(symbol -> DataFrame of actions, first covered date, last covered date)."""
    p, meta = config.EOD_DIR / "actions.parquet", config.EOD_DIR / "actions_meta.json"
    if not p.exists() or not meta.exists():
        return {}, None, None
    m = json.loads(meta.read_text())
    df = pd.read_parquet(p)
    return {s: g for s, g in df.groupby("symbol")}, pd.Timestamp(m["first_file"]), pd.Timestamp(m["last_file"])


def actions_coverage() -> dict:
    """Date range for which the official corporate-actions file has been ingested."""
    by, lo, hi = _actions()
    return {"from": lo, "to": hi, "records": int(sum(len(g) for g in by.values()))}


def actions_for(symbol: str) -> pd.DataFrame:
    """Every listed action for one symbol (ex_date, factor, dividend, kind, purpose)."""
    g = _actions()[0].get(symbol)
    if g is not None:
        return g.drop(columns=["symbol"]).reset_index(drop=True)
    return pd.DataFrame({"ex_date": pd.Series(dtype="datetime64[ns]"), "factor": pd.Series(dtype=float),
                         "dividend": pd.Series(dtype=float), "kind": pd.Series(dtype=str), "purpose": pd.Series(dtype=str)})


def _infer_factor(gap: float, close_ratio: float) -> float | None:
    """gap = open / previous close on the day in question."""
    if not np.isfinite(gap) or gap > 0.86:
        return None
    for f in RATIOS:
        tol = 0.04 if f <= 0.67 else 0.02  # mild ratios look like ordinary crashes; be stricter
        if abs(gap / f - 1) <= tol and abs(close_ratio / f - 1) <= 0.12:
            return f
    return None


def adjust(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Add adjustment columns to one symbol's history.

    action_factor  old shares / new shares applied on that day (1 = none)
    action_source  official / inferred / override / "" (none)
    action_note    the exchange's wording, or what was inferred
    dividend       cash dividend per share going ex that day
    adj_c, ret     price-only adjusted close and daily return
    adj_tr, tr_ret total-return adjusted close and daily return
    """
    df = df.sort_values("d").reset_index(drop=True)
    n = len(df)
    prev = df["c"].shift(1)
    gap, cr = (df["o"] / prev).to_numpy(), (df["c"] / prev).to_numpy()
    day_factor, dividend = np.ones(n), np.zeros(n)
    source, note = np.array([""] * n, dtype=object), np.array([""] * n, dtype=object)
    dates = df["d"].to_numpy()

    by, lo, hi = _actions()
    acts = [by[x] for x in (symbol, *(o for o, _ in earlier_names(symbol))) if x in by]  # actions listed under an old name count
    acts = pd.concat(acts) if acts else None
    if acts is not None:
        for a in acts.itertuples():
            i = int(np.searchsorted(dates, np.datetime64(a.ex_date)))  # first session on or after the ex-date
            if i >= n or (pd.Timestamp(dates[i]) - a.ex_date).days > 10:
                continue
            if a.factor != 1:
                # believe a listed split/bonus only if the price moved like one; the ex-date in the
                # file is sometimes a session off, so look one back and two ahead as well
                hit = next((j for j in (i, i - 1, i + 1, i + 2) if 0 < j < n and day_factor[j] == 1
                            and np.isfinite(gap[j]) and abs(gap[j] / a.factor - 1) <= 0.25), None)
                if hit is None:
                    note[i] = f"listed but not seen in price: {a.purpose}"
                    continue
                i = hit
                day_factor[i] *= a.factor
                source[i] = "official"
            if a.dividend > 0 and i > 0 and a.dividend < 0.5 * float(prev.iloc[i]) * day_factor[i]:
                dividend[i] += a.dividend
            if a.kind:
                note[i] = a.purpose if not note[i] else f"{note[i]} / {a.purpose}"

    # inference: everywhere outside the file's coverage, and for unexplained gaps inside it
    # Inside the file's coverage only deep ratios are inferred (the file misses the odd split, but a
    # 17-25% gap there is far more often a crash than an unlisted bonus). Outside it, all clean ratios.
    for i in np.where(gap < 0.86)[0]:
        if day_factor[i] != 1:
            continue
        f = _infer_factor(gap[i], cr[i])
        covered = lo is not None and lo <= pd.Timestamp(dates[i]) <= hi + pd.Timedelta(days=5)
        if f and covered and f > 0.67:
            continue
        if f:
            day_factor[i] = f
            source[i] = "inferred"
            note[i] = (note[i] + " / " if note[i] else "") + "inferred from the price gap"

    for d, f in _overrides().get(symbol, []):
        hit = df.index[df["d"] == pd.Timestamp(d)]
        if len(hit):
            day_factor[hit[0]] = float(f)
            source[hit[0]] = "override"
            note[hit[0]] = "manual override"

    # price before an action is multiplied by every later action's factor
    after = np.append(np.cumprod(day_factor[::-1])[::-1][1:], 1.0)
    df["action_factor"] = day_factor
    df["action_source"] = source
    df["action_note"] = note
    df["dividend"] = dividend
    df["factor"] = after
    df["adj_c"] = df["c"] * after
    df["ret"] = df["adj_c"].pct_change()
    # total return: yesterday's close in today's share terms is prev * today's factor
    base = (prev * day_factor).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        tr = (df["c"].to_numpy() + dividend) / base - 1
    df["tr_ret"] = tr
    growth = np.cumprod(np.where(np.isfinite(tr), 1 + tr, 1.0))
    df["adj_tr"] = growth / growth[-1] * float(df["c"].iloc[-1]) if n else growth
    return df


@lru_cache(maxsize=1)
def _renames() -> dict[str, tuple[str, pd.Timestamp]]:
    """new symbol -> (the symbol it traded under before, first day under the new symbol).

    A rename keeps the ISIN: the same ISIN shows up under a new symbol within a few sessions of the old symbol's
    last day. Two symbols that share an ISIN but overlap in time are not treated as a rename."""
    rows = duckdb.connect().execute(
        f"""WITH span AS (SELECT symbol, isin, min(d) a, max(d) b FROM {_cm()}
                          WHERE isin IS NOT NULL AND length(isin) = 12 GROUP BY 1, 2)
            SELECT n.symbol, o.symbol, n.a FROM span n JOIN span o ON o.isin = n.isin AND o.symbol <> n.symbol
            WHERE o.b < n.a AND date_diff('day', o.b, n.a) <= 15 ORDER BY n.a""").fetchall()
    return {new: (old, pd.Timestamp(first)) for new, old, first in rows}


def earlier_names(symbol: str) -> list[tuple[str, pd.Timestamp]]:
    """[(old symbol, the day it stopped being used), ...] back through every rename, most recent first."""
    out, seen = [], {symbol}
    while symbol in _renames():
        symbol, until = _renames()[symbol]
        if symbol in seen:
            break
        seen.add(symbol)
        out.append((symbol, until))
    return out


@lru_cache(maxsize=256)
def history(symbol: str) -> pd.DataFrame:
    """One row per session, adjusted for splits and bonuses. Sessions traded under an earlier symbol (a rename,
    recognised by the unchanged ISIN) are included, so a renamed company keeps its full history."""
    q = f"""SELECT d, arg_max(o, volume) o, arg_max(h, volume) h, arg_max(l, volume) l, arg_max(c, volume) c,
                   sum(volume) volume, sum(turnover) turnover
            FROM {_cm()} WHERE symbol = ? AND d < ? GROUP BY d ORDER BY d"""
    con = duckdb.connect()
    parts = [con.execute(q, [symbol, pd.Timestamp("2200-01-01")]).df()]
    for old, until in earlier_names(symbol) if len(parts[0]) else []:
        parts.append(con.execute(q, [old, until]).df())
    df = pd.concat(parts[::-1], ignore_index=True) if len(parts) > 1 else parts[0]
    return adjust(df, symbol) if len(df) else df


@lru_cache(maxsize=64)
def index_history(name: str = "Nifty 50") -> pd.DataFrame:
    df = duckdb.connect().execute(f'SELECT d, o, h, l, c, pe, pb, dy FROM {_idx()} WHERE "index" = ? ORDER BY d', [name]).df()
    df["ret"] = df["c"].pct_change()
    return df


@lru_cache(maxsize=1)
def symbols() -> list[str]:
    rows = duckdb.connect().execute(
        f"SELECT DISTINCT symbol FROM {_cm()} WHERE d >= (SELECT max(d) FROM {_cm()}) - INTERVAL 10 DAY ORDER BY 1").fetchall()
    return [r[0] for r in rows]


@lru_cache(maxsize=1)
def sectors() -> pd.DataFrame:
    p = config.EOD_DIR / "nifty500.csv"
    if not p.exists():
        return pd.DataFrame(columns=["symbol", "company", "sector"])
    df = pd.read_csv(p)
    return pd.DataFrame({"symbol": df["Symbol"], "company": df["Company Name"], "sector": df["Industry"]})


@lru_cache(maxsize=1)
def nifty50() -> set[str]:
    p = config.EOD_DIR / "nifty50.csv"
    return set(pd.read_csv(p)["Symbol"]) if p.exists() else set()


def returns_matrix(syms: list[str], days: int = 750) -> pd.DataFrame:
    """Adjusted daily returns, one column per symbol, last `days` sessions."""
    cols = {}
    for s in syms:
        h = history(s)
        if len(h):
            cols[s] = h.set_index("d")["ret"]
    if not cols:
        return pd.DataFrame()
    return pd.DataFrame(cols).sort_index().iloc[-days:]


def suspicious_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Overnight gaps beyond -25% with no split or bonus applied. `note` carries the exchange's
    wording when the file lists something for that day (a demerger, say), else it is empty."""
    prev = df["c"].shift(1)
    gap = df["o"] / prev
    m = (gap < 0.75) & (df["action_factor"] == 1)
    out = df.loc[m, ["d", "o", "c"]].assign(prev_close=prev[m], gap_pct=(gap[m] - 1) * 100)
    if "action_note" in df.columns:
        out["note"] = df.loc[m, "action_note"]
    return out
