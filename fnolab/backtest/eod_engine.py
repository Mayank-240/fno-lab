"""Daily-bar positional backtests for NSE stock (and index) futures and options.

There is no minute data for stock F&O, so this engine works on the NSE F&O bhavcopy
(one row per contract per day, 2024 onwards). Everything happens at the day's close:
  * enter at the close N trading days before the monthly expiry,
  * a leg's stop is checked on closing prices only (an intraday spike is not seen),
  * exit at the close M trading days before expiry, or settle at expiry at intrinsic
    value off the underlying's close.
Prices are the day's close when the contract traded, otherwise the exchange's
settlement price (counted as a stale fill). Lot sizes come from the same file.
Stock options are physically settled; holding to expiry in the money means delivery,
which this engine treats as a cash difference.
"""
from __future__ import annotations

from datetime import date

import duckdb
import numpy as np
import pandas as pd

from fnolab import config
from fnolab.reference import margin as margin_model
from fnolab.reference import rules

DAILY_WARNING = "daily bars only: entries, exits and stops are at the day's close; moves inside the day are not seen"
TICK = 0.05
COLUMNS = ["id", "group", "tag", "side", "type", "expiry", "strike", "lots", "lot_size", "qty", "entry_time", "entry_price",
           "exit_time", "exit_price", "exit_reason", "points", "gross_pnl", "costs", "net_pnl", "spot_at_entry",
           "stale_fills", "lot_source"]


def _src() -> str:
    return f"read_parquet('{config.EOD_DIR}/fo/*.parquet')"


def have_data() -> bool:
    return any((config.EOD_DIR / "fo").glob("*.parquet"))


def underlyings() -> list[dict]:
    """Symbols that have futures in the latest F&O file, with the span of data for each."""
    if not have_data():
        return []
    rows = duckdb.connect().execute(
        f"""SELECT symbol, min(d)::DATE, max(d)::DATE, count(DISTINCT d), bool_or(kind = 'IDF')
            FROM {_src()} WHERE kind IN ('STF', 'IDF')
            GROUP BY symbol HAVING max(d) = (SELECT max(d) FROM {_src()}) ORDER BY symbol""").fetchall()
    return [{"symbol": r[0], "first": r[1], "last": r[2], "sessions": r[3], "kind": "index" if r[4] else "stock"} for r in rows]


def _load(symbol: str) -> pd.DataFrame:
    df = duckdb.connect().execute(
        f"""SELECT d, kind, expiry, strike, cp, c, settle, underlying, volume, lot
            FROM {_src()} WHERE symbol = ? ORDER BY d""", [symbol]).df()
    df["cp"] = np.where(df["kind"].isin(["STF", "IDF"]), "FUT", df["cp"])
    df["strike"] = df["strike"].fillna(0.0)
    # traded today -> the close; otherwise the exchange's settlement price
    df["px"] = np.where((df["volume"] > 0) & (df["c"] > 0), df["c"], df["settle"])
    df["stale"] = ~((df["volume"] > 0) & (df["c"] > 0))
    return df


def _round(x: float) -> float:
    return round(round(x / TICK) * TICK, 2)


def run(spec: dict, progress=None) -> dict:
    symbol = str(spec["underlying"]).upper()
    start, end = date.fromisoformat(str(spec["start"])), date.fromisoformat(str(spec["end"]))
    df = _load(symbol)
    warnings: dict[str, int] = {DAILY_WARNING: 1}
    if df.empty:
        return {"trades": pd.DataFrame(columns=COLUMNS), "daily": pd.DataFrame(), "warnings": {**warnings, f"no F&O data for {symbol}": 1}}

    def warn(k: str) -> None:
        warnings[k] = warnings.get(k, 0) + 1

    is_index = bool(df["kind"].isin(["IDF", "IDO"]).any())
    slip = float(spec.get("slippage_pct", 0.5)) / 100
    use_costs = bool(spec.get("costs", True))
    entry, exit_ = spec.get("entry") or {}, spec.get("exit") or {}
    dte_in = entry.get("dte")
    entry_dte = int(dte_in[0] if isinstance(dte_in, list) and dte_in else dte_in if dte_in is not None and dte_in != [] else 15)
    hold = exit_.get("hold", "expiry")
    exit_dte = int(exit_.get("dte", 0)) if hold != "expiry" else -1
    legs = spec["legs"]
    overall = spec.get("overall") or {}
    overall_sl, overall_tgt = overall.get("sl_rupees"), overall.get("target_rupees")
    move_to_cost = bool(overall.get("move_sl_to_cost"))

    days = sorted(df["d"].unique())
    day_index = {d: i for i, d in enumerate(days)}
    by_day = {d: g for d, g in df.groupby("d")}
    spot_close = df.groupby("d")["underlying"].first()
    monthlies = sorted(df.loc[df["cp"] == "FUT", "expiry"].unique())
    # an expiry that falls on a holiday is settled on the last session before it
    eff = {e: max((d for d in days if d <= e), default=None) for e in monthlies}

    def dte(d, e) -> int | None:
        last = eff.get(e)
        return None if last is None or e > days[-1] else day_index[last] - day_index[d]

    def quote(g: pd.DataFrame, e, strike: float, cp: str):
        m = g[(g["expiry"] == e) & (g["cp"] == cp)] if cp == "FUT" else g[(g["expiry"] == e) & (g["cp"] == cp) & (g["strike"] == strike)]
        return None if m.empty else m.iloc[0]

    def pick(g: pd.DataFrame, leg: dict, e, spot: float):
        cp = leg["type"]
        if cp == "FUT":
            return 0.0
        ks = np.sort(g[(g["expiry"] == e) & (g["cp"] == cp) & (g["px"] > 0)]["strike"].unique())
        if not len(ks):
            return None
        rule = leg.get("strike") or {"by": "atm", "value": 0}
        sign = 1 if cp == "CE" else -1
        by, val = rule.get("by", "atm"), float(rule.get("value", 0))
        if by == "pct_otm":
            return float(ks[np.argmin(np.abs(ks - spot * (1 + sign * val / 100)))])
        if by not in ("atm", "atm_forward"):
            raise ValueError(f"the daily engine selects strikes by 'atm' or 'pct_otm', not {by!r}")
        a = int(np.argmin(np.abs(ks - spot))) + sign * int(round(val))  # N listed strikes out of the money
        return float(ks[min(max(a, 0), len(ks) - 1)])

    def charge(kind: str, side: int, px: float, qty: int, d) -> float:
        return sum(rules.trade_charges("NSE", kind, side, px, qty, pd.Timestamp(d).date()).values()) if use_costs else 0.0

    open_pos: list[dict] = []
    closed: list[dict] = []
    daily, group, next_id, prev_equity = [], 0, 1, 0.0
    done_expiries: set = set()

    def close(p: dict, d, px: float, reason: str, stale: bool, slip_it: bool = True) -> None:
        kind = "FUT" if p["type"] == "FUT" else "OPT"
        if slip_it:
            px = max(_round(px * (1 - p["sgn"] * slip)), TICK if kind == "OPT" else 0.0)
            p["costs"] += charge(kind, -p["sgn"], px, p["qty"], d)
        p.update(exit_time=pd.Timestamp(d) + pd.Timedelta(hours=15, minutes=30), exit_price=px, exit_reason=reason, mark=px)
        p["stale_fills"] += int(stale)
        open_pos.remove(p)
        closed.append(p)

    in_range = [d for d in days if start <= pd.Timestamp(d).date() <= end]
    for n, d in enumerate(in_range):
        g = by_day[d]
        spot = float(spot_close[d])
        # 1. manage what is open: stops, targets, timed exit, expiry settlement. Everything is judged
        #    on today's closing price; a stop moved today (trailing, move-to-cost) takes effect tomorrow.
        stopped_groups: set = set()
        for p in list(open_pos):
            q = quote(g, p["expiry"], p["strike"], p["type"])
            last_day = eff.get(p["expiry"]) == d or p["expiry"] <= d
            if last_day:
                px = spot if p["type"] == "FUT" else max(spot - p["strike"], 0.0) if p["type"] == "CE" else max(p["strike"] - spot, 0.0)
                if use_costs and p["type"] != "FUT":
                    p["costs"] += sum(rules.exercise_charges(p["sgn"], px, p["qty"], pd.Timestamp(d).date()).values())
                close(p, d, px, "expiry settlement", False, slip_it=False)
                continue
            if q is None:
                warn("contract missing from the file (corporate action?): closed at the last known price")
                close(p, d, p["mark"], "contract vanished", True)
                continue
            p["mark"] = float(q["px"])
            p["stale_now"] = bool(q["stale"])
            left = dte(d, p["expiry"])
            if p["sl"] is not None and (p["mark"] - p["sl"]) * p["sgn"] <= 0:
                stopped_groups.add(p["group"])
                close(p, d, p["mark"], "stop-loss (close)", bool(q["stale"]))
            elif p["target"] is not None and (p["mark"] - p["target"]) * p["sgn"] >= 0:
                close(p, d, p["mark"], "target (close)", bool(q["stale"]))
            elif exit_dte >= 0 and left is not None and left <= exit_dte:
                close(p, d, p["mark"], "time exit", bool(q["stale"]))
            elif p["trail_pct"]:  # tighten only, from the best close so far
                p["best"] = min(p["best"], p["mark"]) if p["sgn"] < 0 else max(p["best"], p["mark"])
                level = _round(p["best"] * (1 - p["sgn"] * p["trail_pct"] / 100))
                p["sl"] = level if p["sl"] is None else (min(p["sl"], level) if p["sgn"] < 0 else max(p["sl"], level))
        if move_to_cost:
            for p in open_pos:
                if p["group"] in stopped_groups:
                    p["sl"] = p["entry_price"]
        # overall rupee stop / target on the whole structure (gross, like the minute engine)
        if (overall_sl or overall_tgt) and open_pos:
            g_id = open_pos[0]["group"]
            pnl = sum((p["exit_price"] - p["entry_price"]) * p["sgn"] * p["qty"] for p in closed if p["group"] == g_id) + \
                sum((p["mark"] - p["entry_price"]) * p["sgn"] * p["qty"] for p in open_pos)
            reason = "overall stop-loss (close)" if overall_sl and pnl <= -abs(overall_sl) else \
                "overall target (close)" if overall_tgt and pnl >= abs(overall_tgt) else None
            if reason:
                for p in list(open_pos):
                    close(p, d, p["mark"], reason, p.get("stale_now", False))
        # 2. enter the next cycle, once per expiry, only when flat
        if not open_pos:
            for e in monthlies:
                left = dte(d, e) if e >= d else None
                if left is None or e in done_expiries or left != entry_dte:
                    continue
                done_expiries.add(e)
                picks = []
                for k, leg in enumerate(legs):
                    e_leg = e
                    if leg.get("expiry") == "next_monthly":
                        later = [x for x in monthlies if x > e]
                        e_leg = later[0] if later else None
                    strike = pick(g, leg, e_leg, spot) if e_leg is not None else None
                    q = quote(g, e_leg, strike, leg["type"]) if strike is not None else None
                    if q is None or not q["px"] > 0:
                        picks = None
                        break
                    picks.append((k, leg, e_leg, strike, q))
                if not picks:
                    warn("entry skipped: a leg had no listed contract or price")
                    continue
                if any(pd.isna(q["lot"]) for *_, q in picks):
                    warn("entry skipped: the exchange's daily file gives no lot size before 2024")
                    continue
                group += 1
                for k, leg, e_leg, strike, q in picks:
                    sgn = 1 if leg["side"].upper() == "BUY" else -1
                    kind = "FUT" if leg["type"] == "FUT" else "OPT"
                    px = _round(float(q["px"]) * (1 + sgn * slip))
                    lots, lot = int(leg.get("lots", 1)), int(q["lot"])
                    p = {"id": next_id, "group": group, "tag": f"leg{k + 1}", "side": "BUY" if sgn > 0 else "SELL", "sgn": sgn,
                         "type": leg["type"], "expiry": e_leg, "strike": int(strike) if float(strike).is_integer() else float(strike),
                         "lots": lots, "lot_size": lot, "qty": lots * lot,
                         "entry_time": pd.Timestamp(d) + pd.Timedelta(hours=15, minutes=30), "entry_price": px, "mark": px,
                         "sl": _round(px * (1 - sgn * float(leg["sl_pct"]) / 100)) if leg.get("sl_pct") else None,
                         "target": _round(px * (1 + sgn * float(leg["target_pct"]) / 100)) if leg.get("target_pct") else None,
                         "trail_pct": float(leg["trail_pct"]) if leg.get("trail_pct") else None, "best": px,
                         "costs": 0.0, "spot_at_entry": spot, "stale_fills": int(bool(q["stale"])), "lot_source": "bhavcopy"}
                    p["costs"] += charge(kind, sgn, px, p["qty"], d)
                    next_id += 1
                    open_pos.append(p)
                break
        # 3. mark to market
        legs_now = [{"cp": p["type"], "strike": p["strike"], "side": p["sgn"], "qty": p["qty"], "price": p["mark"],
                     "t_years": max((pd.Timestamp(p["expiry"]) - pd.Timestamp(d)).days, 0.25) / 365} for p in open_pos]
        mgn = margin_model.estimate(legs_now, spot, "index" if is_index else "stock", symbol, pd.Timestamp(d).date())["total"] if legs_now else 0.0
        equity = sum((p["exit_price"] - p["entry_price"]) * p["sgn"] * p["qty"] - p["costs"] for p in closed) + \
            sum((p["mark"] - p["entry_price"]) * p["sgn"] * p["qty"] - p["costs"] for p in open_pos)
        daily.append({"date": pd.Timestamp(d), "pnl": equity - prev_equity, "equity": equity,
                      "open_positions": len(open_pos), "spot_close": spot, "margin": mgn})
        prev_equity = equity
        if progress and n % 20 == 0:
            progress(n / max(len(in_range), 1))

    rows = []
    for p in closed + open_pos:
        px = p.get("exit_price", p["mark"])
        pts = (px - p["entry_price"]) * p["sgn"]
        rows.append({"id": p["id"], "group": p["group"], "tag": p["tag"], "side": p["side"], "type": p["type"],
                     "expiry": pd.Timestamp(p["expiry"]), "strike": p["strike"], "lots": p["lots"], "lot_size": p["lot_size"],
                     "qty": p["qty"], "entry_time": p["entry_time"], "entry_price": p["entry_price"],
                     "exit_time": p.get("exit_time"), "exit_price": px, "exit_reason": p.get("exit_reason", "still open at end of test"),
                     "points": pts, "gross_pnl": pts * p["qty"], "costs": p["costs"], "net_pnl": pts * p["qty"] - p["costs"],
                     "spot_at_entry": p["spot_at_entry"], "stale_fills": p["stale_fills"], "lot_source": p["lot_source"]})
    trades = pd.DataFrame(rows, columns=COLUMNS)
    if len(trades):
        trades = trades.sort_values(["entry_time", "id"]).reset_index(drop=True)
        trades["exit_time"] = pd.to_datetime(trades["exit_time"])
    return {"trades": trades, "daily": pd.DataFrame(daily), "warnings": warnings}
