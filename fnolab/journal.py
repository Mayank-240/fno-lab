"""Trade journal: read a broker tradebook, match each fill to the minute data, and
measure what was actually paid against what the bar offered."""
from __future__ import annotations

import re
from datetime import date
from functools import lru_cache

import duckdb

import numpy as np
import pandas as pd

from fnolab import config
from fnolab.data.minute import DayData, monthly_expiries, trading_days
from fnolab.reference import rules

ALIASES = {
    "symbol": ["symbol", "tradingsymbol", "trading symbol", "instrument", "scrip", "contract"],
    "time": ["order_execution_time", "trade_time", "time", "trade time", "execution time", "date time", "datetime", "trade_date", "date"],
    "side": ["trade_type", "side", "type", "buy/sell", "transaction type", "b/s"],
    "qty": ["quantity", "qty", "qty.", "filled qty", "traded qty"],
    "price": ["price", "trade price", "avg. price", "average price", "avg price"],
}
MONTHS = {m: i + 1 for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}
WEEKLY_MONTH = {**{str(i): i for i in range(1, 10)}, "O": 10, "N": 11, "D": 12}
NO_MINUTE = "recognised, no minute data"


@lru_cache(maxsize=1)
def _fo_names() -> dict:
    """NSE F&O symbols from the daily file -> {symbol: sorted monthly expiries}. Empty if not downloaded."""
    if not any((config.EOD_DIR / "fo").glob("*.parquet")):
        return {}
    rows = duckdb.connect().execute(
        f"""SELECT symbol, list(DISTINCT expiry::DATE) FROM read_parquet('{config.EOD_DIR}/fo/*.parquet')
            WHERE kind IN ('STF', 'IDF') GROUP BY symbol""").fetchall()
    return {r[0]: sorted(r[1]) for r in rows}


@lru_cache(maxsize=1)
def _patterns():
    # longest names first so BANKNIFTY wins over NIFTY, and M&M / BAJAJ-AUTO are matched literally
    names = sorted(set(config.UNDERLYINGS) | set(_fo_names()), key=len, reverse=True)
    alt = "|".join(re.escape(n) for n in names)
    return (re.compile(rf"^({alt})(\d{{2}})([A-Z]{{3}})(?:(\d+(?:\.\d+)?)(CE|PE)|FUT)$"),
            re.compile(rf"^({alt})(\d{{2}})([1-9OND])(\d{{2}})(\d+(?:\.\d+)?)(CE|PE)$"))


def _monthly_expiry(name: str, yy: int, mon: int) -> date | None:
    """The contract's monthly expiry: minute archive first, then the NSE daily file, then NIFTY's
    (stock and index monthlies expire together on NSE). None if that month is outside all data."""
    sources = []
    if name in config.UNDERLYINGS:
        try:
            sources.append(monthly_expiries(name))
        except Exception:
            pass
    sources.append(_fo_names().get(name, []))
    if name not in config.UNDERLYINGS or config.UNDERLYINGS[name]["exchange"] == "NSE":
        try:
            sources.append(monthly_expiries("NIFTY"))
        except Exception:
            pass
    for src in sources:
        ex = [e for e in src if e.year == yy and e.month == mon]
        if ex:
            return ex[-1]
    return None


def _strike(txt: str):
    v = float(txt)
    return int(v) if v.is_integer() else v


def guess_columns(df: pd.DataFrame) -> dict:
    low = {c.lower().strip(): c for c in df.columns}
    return {k: next((low[a] for a in v if a in low), None) for k, v in ALIASES.items()}


def parse_symbol(sym: str) -> dict | None:
    """NIFTY26DEC25000CE (monthly), NIFTY26D0825000CE (weekly), NIFTY26DECFUT; also stock and other
    index F&O symbols listed in the NSE daily file, e.g. RELIANCE26DEC1400CE or M&M26DECFUT.
    `has_minute_data` says whether fills can be matched to minute bars."""
    s = str(sym).upper().replace(" ", "")
    monthly, weekly = _patterns()
    m = monthly.match(s)
    if m and m.group(3) in MONTHS:
        name, yy, mon = m.group(1), 2000 + int(m.group(2)), MONTHS[m.group(3)]
        ex = _monthly_expiry(name, yy, mon)
        if ex is None and name in config.UNDERLYINGS:
            return None
        return {"underlying": name, "expiry": ex, "strike": _strike(m.group(4)) if m.group(4) else 0, "cp": m.group(5) or "FUT",
                "has_minute_data": name in config.UNDERLYINGS}
    m = weekly.match(s)
    if m:
        try:
            ex = date(2000 + int(m.group(2)), WEEKLY_MONTH[m.group(3)], int(m.group(4)))
        except ValueError:
            return None
        return {"underlying": m.group(1), "expiry": ex, "strike": _strike(m.group(5)), "cp": m.group(6),
                "has_minute_data": m.group(1) in config.UNDERLYINGS}
    return None


def analyse(rows: pd.DataFrame, model_slippage_pct: float = 0.5) -> dict:
    """rows: symbol, time, side, qty, price (already mapped)."""
    f = rows.copy()
    f["time"] = pd.to_datetime(f["time"], errors="coerce")
    f["qty"] = pd.to_numeric(f["qty"], errors="coerce").abs()
    f["price"] = pd.to_numeric(f["price"], errors="coerce")
    f["side"] = f["side"].astype(str).str.upper().str[0].map({"B": 1, "S": -1})
    f = f.dropna(subset=["time", "qty", "price", "side"]).sort_values("time").reset_index(drop=True)
    parsed = f["symbol"].map(parse_symbol)
    f["ok"] = parsed.notna()
    unknown = sorted(f.loc[~f["ok"], "symbol"].astype(str).unique())[:20]
    for k in ("underlying", "expiry", "strike", "cp"):
        f[k] = parsed.map(lambda p, k=k: p[k] if p else None)
    days: dict = {}
    has_clock = (f["time"].dt.hour * 60 + f["time"].dt.minute).gt(0).any()
    out = []
    for r in f[f["ok"]].itertuples():
        d, key = r.time.date(), (r.underlying, r.time.date())
        if r.underlying not in config.UNDERLYINGS:  # stock or other-index F&O: no minute bars to compare with
            out.append({"time": r.time, "symbol": r.symbol, "side": "BUY" if r.side > 0 else "SELL", "qty": r.qty, "price": r.price,
                        "underlying": r.underlying, "expiry": pd.Timestamp(r.expiry) if r.expiry is not None else pd.NaT,
                        "strike": r.strike, "type": r.cp, "bar_low": np.nan, "bar_high": np.nan, "bar_mid": np.nan,
                        "adverse": np.nan, "adverse_pct": np.nan, "status": NO_MINUTE})
            continue
        if key not in days:
            try:
                days[key] = DayData(r.underlying, d) if d in set(trading_days(r.underlying)) else None
            except KeyError:
                days[key] = None
        day = days[key]
        rec = {"time": r.time, "symbol": r.symbol, "side": "BUY" if r.side > 0 else "SELL", "qty": r.qty, "price": r.price,
               "underlying": r.underlying, "expiry": pd.Timestamp(r.expiry), "strike": r.strike, "type": r.cp,
               "bar_low": np.nan, "bar_high": np.nan, "bar_mid": np.nan, "adverse": np.nan, "adverse_pct": np.nan, "status": "no data for that day"}
        s = None if day is None else (day.future(r.expiry) if r.cp == "FUT" else day.option(r.expiry, r.strike, r.cp))
        if s is not None and has_clock:
            i = int(np.searchsorted(day.grid, np.datetime64(r.time.floor("min"))))
            if i < day.n and day.grid[i] == np.datetime64(r.time.floor("min")) and np.isfinite(s.h[i]):
                mid = (s.h[i] + s.l[i]) / 2
                adverse = (r.price - mid) * r.side  # paid above mid when buying / received below when selling
                inside = s.l[i] - 0.051 <= r.price <= s.h[i] + 0.051
                rec.update(bar_low=float(s.l[i]), bar_high=float(s.h[i]), bar_mid=float(mid), adverse=float(adverse),
                           adverse_pct=float(adverse / mid * 100) if mid > 0 else np.nan,
                           status="matched" if inside else "price outside that minute's range")
            else:
                rec["status"] = "no bar in that minute"
        elif s is not None:
            rec["status"] = "file has dates but no times"
        out.append(rec)
    fills = pd.DataFrame(out)
    trips = _round_trips(fills) if len(fills) else pd.DataFrame()
    summary: dict = {"fills": int(len(f)), "recognised": int(f["ok"].sum()), "unknown_symbols": unknown}
    no_minute = fills[fills["status"] == NO_MINUTE] if len(fills) else fills
    summary["no_minute_data"] = int(len(no_minute))
    findings = []
    if len(fills):
        m = fills[fills["status"] == "matched"]
        summary.update(matched=int(len(m)), outside_range=int((fills["status"] == "price outside that minute's range").sum()))
        if len(m):
            w = (m["adverse"] * m["qty"]).sum()
            turnover = (m["price"] * m["qty"]).sum()
            summary.update(avg_adverse_pct=float(w / turnover * 100) if turnover else None, adverse_rupees=float(w),
                           median_adverse_pct=float(m["adverse_pct"].median()))
            a = summary["avg_adverse_pct"]
            lvl = "risk" if a > 2 * model_slippage_pct else "watch" if a > model_slippage_pct else "good"
            how = f"{a:.2f}% worse than" if a > 0 else f"{abs(a):.2f}% better than" if a < 0 else "exactly at"
            findings.append((lvl, f"Your fills were on average {how} the middle of the minute's range; backtests here assume {model_slippage_pct}% worse",
                             "good if at or under the assumption, risk above twice it. Mid-of-range is a proxy: the data has no bid or ask"))
        if summary["outside_range"] > 0.1 * len(fills):
            findings.append(("watch", f"{summary['outside_range']} fills are outside their minute's high-low range", "check the tradebook's time zone and clock; these are left out of the slippage figure"))
    if len(trips):
        summary.update(round_trips=int(len(trips)), gross_pnl=float(trips["gross_pnl"].sum()), costs=float(trips["costs"].sum()),
                       net_pnl=float(trips["net_pnl"].sum()), win_rate_pct=float((trips["net_pnl"] > 0).mean() * 100))
        if summary["gross_pnl"]:
            share = summary["costs"] / abs(summary["gross_pnl"]) * 100
            findings.append(("risk" if share > 60 else "watch" if share > 30 else "good", f"Estimated charges are {share:.0f}% of your gross result",
                             "from reference/charges.yaml; watch above 30%, risk above 60%"))
        by_hour = trips.groupby(trips["exit_time"].dt.hour)["net_pnl"].agg(["count", "sum"]).reset_index().set_axis(["hour", "trades", "net_pnl"], axis=1)
    else:
        by_hour = pd.DataFrame()
    if len(no_minute):
        names = sorted(no_minute["underlying"].unique())
        findings.append(("info", f"{len(no_minute)} fill(s) in {len(names)} underlying(s) without minute data ({', '.join(names[:4])}{'…' if len(names) > 4 else ''}): "
                                 "P&L and charges are computed, fill quality is not",
                         f"minute bars exist only for {', '.join(config.UNDERLYINGS)}"))
    if unknown:
        findings.append(("watch", f"{len(unknown)} symbol(s) not recognised and left out, e.g. {', '.join(unknown[:3])}",
                         "not an NSE/BSE F&O symbol this platform knows (equity, currency and MCX tradingsymbols are not read)"))
    return {"summary": summary, "fills": fills, "round_trips": trips, "by_hour": by_hour,
            "findings": [{"level": a, "headline": b, "rule": c} for a, b, c in findings]}


def _round_trips(fills: pd.DataFrame) -> pd.DataFrame:
    """First-in-first-out matching per contract."""
    out = []
    for sym, g in fills.groupby("symbol", sort=False):
        book: list[list] = []  # [signed qty remaining, price, time]
        for r in g.sort_values("time").itertuples():
            side, qty = (1 if r.side == "BUY" else -1), r.qty
            exch = config.UNDERLYINGS.get(r.underlying, {}).get("exchange", "NSE")  # stock and other-index F&O trade on NSE
            kind = "FUT" if r.type == "FUT" else "OPT"
            while qty > 0 and book and np.sign(book[0][0]) == -side:
                lot = book[0]
                n = min(qty, abs(lot[0]))
                open_side = int(np.sign(lot[0]))
                gross = (r.price - lot[1]) * n * open_side
                costs = sum(rules.trade_charges(exch, kind, open_side, lot[1], n, lot[2].date()).values()) + \
                    sum(rules.trade_charges(exch, kind, side, r.price, n, r.time.date()).values())
                out.append({"symbol": sym, "side": "LONG" if open_side > 0 else "SHORT", "qty": n, "entry_time": lot[2], "entry_price": lot[1],
                            "exit_time": r.time, "exit_price": r.price, "gross_pnl": gross, "costs": costs, "net_pnl": gross - costs})
                lot[0] -= open_side * n
                qty -= n
                if lot[0] == 0:
                    book.pop(0)
            if qty > 0:
                book.append([side * qty, r.price, r.time])
    return pd.DataFrame(out)
