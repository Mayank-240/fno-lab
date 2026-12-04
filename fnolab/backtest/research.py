"""Analysis built on finished runs: trade drill-down, walk-forward, combining strategies."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from fnolab.backtest import metrics
from fnolab.data.minute import DayData, trading_days
from fnolab.fmt import inr

MAX_DRILL_DAYS = 12


def trade_chart(underlying: str, trades: pd.DataFrame, group: int) -> dict:
    """Minute series of spot and every leg of one trade (all legs sharing a group id)."""
    legs = trades[trades["group"] == group].sort_values("entry_time")
    if legs.empty:
        return {}
    first, last = legs["entry_time"].min().date(), legs["exit_time"].max().date()
    days = [d for d in trading_days(underlying) if first <= d <= last]
    truncated = len(days) > MAX_DRILL_DAYS
    days = days[:MAX_DRILL_DAYS]
    step = 1 if len(days) <= 2 else 5 if len(days) <= 6 else 15  # thin out long holds
    contracts = legs[["type", "expiry", "strike"]].drop_duplicates().to_dict("records")
    names = [f"{int(c['strike'])} {c['type']}" if c["type"] != "FUT" else "Future" for c in contracts]
    if len(set(names)) < len(names):  # same strike in two expiries
        names = [f"{n} {pd.Timestamp(c['expiry']):%d %b}" for n, c in zip(names, contracts)]
    rows = []
    for d in days:
        try:
            day = DayData(underlying, d)
        except KeyError:
            continue
        idx = np.arange(0, day.n, step)
        cols = {"t": pd.to_datetime(day.grid[idx]).strftime("%Y-%m-%dT%H:%M"), "spot": day.spot[idx]}
        for name, c in zip(names, contracts):
            e = pd.Timestamp(c["expiry"]).date()
            s = day.future(e) if c["type"] == "FUT" else day.option(e, int(c["strike"]), c["type"])
            cols[name] = s.c[idx] if s is not None else np.full(len(idx), np.nan)
        rows.append(pd.DataFrame(cols))
    series = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def snap(ts):  # the plotted bar at or before a timestamp
        ts = pd.Timestamp(ts)
        return ts.floor(f"{step}min").strftime("%Y-%m-%dT%H:%M") if step > 1 else ts.strftime("%Y-%m-%dT%H:%M")

    marks = []
    for r in legs.itertuples():
        name = names[contracts.index({"type": r.type, "expiry": r.expiry, "strike": r.strike})]
        marks.append({"leg": name, "kind": "entry", "t": snap(r.entry_time), "time": r.entry_time, "price": r.entry_price,
                      "label": f"{r.side} {r.qty}"})
        marks.append({"leg": name, "kind": "exit", "t": snap(r.exit_time), "time": r.exit_time, "price": r.exit_price,
                      "label": r.exit_reason})
    return {"group": int(group), "legs": names, "series": series, "marks": marks, "step_minutes": step,
            "truncated": truncated, "net_pnl": float(legs["net_pnl"].sum()), "table": legs.drop(columns=["id"], errors="ignore")}


# ---------------------------------------------------------------- walk-forward


def _score(pnl: pd.Series, metric: str) -> float:
    if metric == "pnl_over_drawdown":
        eq = pnl.cumsum()
        dd = float((eq - eq.cummax().clip(lower=0)).min())
        return float(pnl.sum() / abs(dd)) if dd < 0 else float(pnl.sum())
    if metric == "sharpe":
        return float(pnl.mean() / pnl.std()) if pnl.std() > 0 else 0.0
    return float(pnl.sum())


def walk_forward(daily: pd.DataFrame, combos: list[dict], train_months: int = 12, test_months: int = 3,
                 metric: str = "net_pnl") -> dict:
    """Choose the best setting on each training window, then score it on the months that follow.

    `daily` has one column of daily P&L per combination (from one full-period sweep).
    Slicing one long run into windows is exact for intraday strategies; for positional
    ones a trade open across a window edge is split between the two windows.
    """
    daily = daily.sort_index()
    start, end = daily.index[0], daily.index[-1]
    windows, oos = [], []
    t0 = pd.Timestamp(start).to_period("M").to_timestamp()
    while True:
        train_end = t0 + pd.DateOffset(months=train_months)
        test_end = train_end + pd.DateOffset(months=test_months)
        if train_end > end:
            break
        tr, te = daily[(daily.index >= t0) & (daily.index < train_end)], daily[(daily.index >= train_end) & (daily.index < test_end)]
        if len(tr) < 20 or te.empty:
            break
        scores = {c: _score(tr[c], metric) for c in daily.columns}
        best = max(scores, key=scores.get)
        oos.append(te[best])
        best_possible = max(float(te[c].sum()) for c in daily.columns)
        windows.append({"train_from": tr.index[0], "train_to": tr.index[-1], "test_from": te.index[0], "test_to": te.index[-1],
                        "chosen": combos[best], "train_pnl_per_day": float(tr[best].mean()),
                        "test_pnl": float(te[best].sum()), "test_pnl_per_day": float(te[best].mean()),
                        "best_setting_in_test": best_possible})
        t0 = t0 + pd.DateOffset(months=test_months)
    if not windows:
        return {"windows": [], "findings": [{"level": "risk", "headline": "Not enough history for one training and one test window",
                                              "rule": f"needs at least {train_months + test_months} months"}]}
    pnl = pd.concat(oos)
    eq = pnl.cumsum()
    w = pd.DataFrame(windows)
    is_day, oos_day = float(w["train_pnl_per_day"].mean()), float(pnl.mean())
    eff = oos_day / is_day if is_day > 0 else float("nan")
    wins = int((w["test_pnl"] > 0).sum())
    f = []
    if is_day <= 0:
        f.append(("risk", "Even the best setting lost money on the training windows, on average", "nothing to carry forward"))
    elif oos_day <= 0:
        f.append(("risk", f"Chosen settings earned {inr(is_day)}/day in training but {inr(oos_day)}/day on the unseen months that followed",
                  "the tuned edge did not survive out of sample"))
    elif eff < 0.5:
        f.append(("watch", f"Out of sample the chosen settings kept {eff * 100:.0f}% of their training-window profit per day", "watch below 50%"))
    else:
        f.append(("good", f"Out of sample the chosen settings kept {eff * 100:.0f}% of their training-window profit per day", "good at 50% or more"))
    f.append(("good" if wins >= 0.6 * len(w) else "watch" if wins >= 0.4 * len(w) else "risk",
              f"{wins} of {len(w)} unseen test windows were profitable", "good at 60% or more, risk under 40%"))
    changes = sum(1 for a, b in zip(windows, windows[1:]) if a["chosen"] != b["chosen"])
    if len(windows) > 2:
        f.append(("watch" if changes >= 0.7 * (len(windows) - 1) else "info",
                  f"The best setting changed in {changes} of {len(windows) - 1} steps", "frequent changes suggest the optimum is noise"))
    return {"windows": windows, "equity": pd.DataFrame({"date": eq.index, "equity": eq.values}),
            "oos_net_pnl": float(pnl.sum()), "oos_max_drawdown": float((eq - eq.cummax().clip(lower=0)).min()),
            "oos_days": int(len(pnl)), "efficiency": eff,
            "findings": [{"level": a, "headline": b, "rule": c} for a, b, c in f]}


# ---------------------------------------------------------------- combining strategies


def combine(runs: list[dict], capital: float | None = None) -> dict:
    """runs: [{name, daily: DataFrame(date, pnl[, margin])}]. All strategies traded together, one unit each."""
    pnl = pd.DataFrame({r["name"]: r["daily"].set_index("date")["pnl"] for r in runs}).sort_index().fillna(0.0)
    total = pnl.sum(axis=1)
    eq = total.cumsum()
    dd = eq - eq.cummax().clip(lower=0)
    margin = pd.DataFrame({r["name"]: r["daily"].set_index("date")["margin"] for r in runs if "margin" in r["daily"]}).fillna(0.0).sum(axis=1)
    both = pnl.loc[(pnl != 0).sum(axis=1) >= 2]
    corr = both.corr() if len(both) > 20 else pnl.corr()
    solo_dd = {c: float((pnl[c].cumsum() - pnl[c].cumsum().cummax().clip(lower=0)).min()) for c in pnl}
    years = max((pnl.index[-1] - pnl.index[0]).days / 365.25, 1 / 365.25)
    out = {
        "equity": pd.DataFrame({"date": eq.index, "combined": eq.values, **{c: pnl[c].cumsum().values for c in pnl}}),
        "net_pnl": float(total.sum()), "max_drawdown": float(dd.min()), "sum_of_solo_drawdowns": float(sum(solo_dd.values())),
        "sharpe_daily": float(total.mean() / total.std() * np.sqrt(252)) if total.std() > 0 else None,
        "peak_margin_estimate": float(margin.max()) if len(margin) else None, "years": years,
        "corr": {"names": list(corr.columns), "matrix": corr.values},
        "parts": [{"name": c, "net_pnl": float(pnl[c].sum()), "max_drawdown": solo_dd[c]} for c in pnl],
    }
    f = []
    benefit = 1 - out["max_drawdown"] / out["sum_of_solo_drawdowns"] if out["sum_of_solo_drawdowns"] < 0 else 0
    f.append(("good" if benefit > 0.3 else "info", f"Combined drawdown {inr(out['max_drawdown'])} is {benefit * 100:.0f}% smaller than the separate drawdowns added up",
              "good above 30%: the strategies lose at different times"))
    hot = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr.columns) for b in corr.columns[i + 1:] if corr.loc[a, b] > 0.6]
    if hot:
        f.append(("watch", f"{hot[0][0]} and {hot[0][1]} move together (correlation {hot[0][2]:.2f}); running both adds size more than diversification",
                  "watch above 0.6 on days both traded"))
    worst = total.nsmallest(1)
    f.append(("info", f"Worst combined day {inr(float(worst.iloc[0]))} on {worst.index[0]:%d %b %Y}", "all strategies on the same day"))
    out["findings"] = [{"level": a, "headline": b, "rule": c} for a, b, c in f]
    g = book_greeks(runs)
    out["greeks"] = {k: v for k, v in g.items() if k not in ("series", "findings")}
    return out


def book_greeks(runs: list[dict], max_abs_delta: float | None = None, max_abs_vega: float | None = None) -> dict:
    """End-of-day net delta and vega of several runs held together, with optional limits.

    This REPORTS what the book carried overnight; nothing was enforced during the backtests.
    Intraday-only strategies are flat at the close and contribute zero.
    """
    have = [r for r in runs if "net_delta" in r["daily"].columns]
    missing = [r["name"] for r in runs if "net_delta" not in r["daily"].columns]
    if not have:
        return {"available": False, "missing": missing, "series": pd.DataFrame(), "findings": [
            {"level": "info", "headline": "Greeks are not available for runs saved before this feature", "rule": "re-run and save them to see the book's delta and vega"}]}
    delta = pd.DataFrame({r["name"]: r["daily"].set_index("date")["net_delta"] for r in have}).sort_index().fillna(0.0).sum(axis=1)
    vega = pd.DataFrame({r["name"]: r["daily"].set_index("date")["net_vega"] for r in have}).sort_index().fillna(0.0).sum(axis=1)
    out = {"available": True, "missing": missing,
           "series": pd.DataFrame({"date": delta.index, "net_delta": delta.values, "net_vega": vega.values}),
           "peak_abs_delta": float(delta.abs().max()), "peak_abs_delta_day": delta.abs().idxmax(),
           "peak_abs_vega": float(vega.abs().max()), "peak_abs_vega_day": vega.abs().idxmax(),
           "days_with_overnight_risk": int(((delta != 0) | (vega != 0)).sum()), "days": int(len(delta))}
    f = []
    if out["days_with_overnight_risk"] == 0:
        f.append(("info", "Nothing was carried overnight: every strategy was flat at each close", "delta and vega are measured at the close, so intraday-only books show zero"))
    for name, series, limit, unit in (("delta", delta, max_abs_delta, " units of the underlying"), ("vega", vega, max_abs_vega, " rupees per volatility point")):
        if limit is None:
            continue
        breach = series[series.abs() > limit]
        out[f"{name}_breach_days"] = int(len(breach))
        if len(breach):
            worst = breach.abs().idxmax()
            out[f"{name}_worst_breach"] = {"date": worst, "value": float(series[worst])}
            f.append(("risk" if len(breach) > 0.1 * len(series) else "watch",
                      f"Net {name} was beyond the limit of {limit:,.0f} on {len(breach)} of {len(series)} closes; the furthest was {series[worst]:,.0f}{unit} on {worst:%d %b %Y}",
                      "watch on any breach, risk if more than 10% of closes. Reported after the fact: the backtests did not enforce it"))
        else:
            f.append(("good", f"Net {name} stayed within the limit of {limit:,.0f} at every close (peak {series.abs().max():,.0f})", "no close beyond the limit"))
    if missing:
        f.append(("info", f"Left out, saved before Greeks were recorded: {', '.join(missing)}", "re-run and save them to include them"))
    out["findings"] = [{"level": a, "headline": b, "rule": c} for a, b, c in f]
    return out


def forward_split(daily: pd.DataFrame, trades: pd.DataFrame, started: date) -> dict:
    """Compare a strategy before and after the date you committed to it."""
    ts = pd.Timestamp(started)
    a, b = daily[daily["date"] < ts], daily[daily["date"] >= ts]

    def stats(d: pd.DataFrame, t: pd.DataFrame) -> dict:
        g = t.groupby("group")["net_pnl"].sum() if len(t) else pd.Series(dtype=float)
        return {"sessions": int(len(d)), "net_pnl": float(d["pnl"].sum()), "pnl_per_day": float(d["pnl"].mean()) if len(d) else None,
                "trades": int(len(g)), "win_rate_pct": float((g > 0).mean() * 100) if len(g) else None,
                "worst_day": float(d["pnl"].min()) if len(d) else None,
                "max_drawdown": float(metrics.drawdown(d["pnl"].cumsum()).min()) if len(d) else None}

    tb = trades[trades["entry_time"] < ts] if len(trades) else trades
    tf = trades[trades["entry_time"] >= ts] if len(trades) else trades
    base, fwd = stats(a, tb), stats(b, tf)
    f = []
    if fwd["sessions"] == 0:
        f.append(("info", f"No sessions yet since {ts:%d %b %Y}; update the data to start tracking", "forward period is empty"))
    else:
        if fwd["sessions"] < 20:
            f.append(("info", f"Only {fwd['sessions']} forward sessions: too few to judge", "needs about 20 sessions"))
        if base["sessions"] > 20 and len(a) > 1:
            se = a["pnl"].std() / np.sqrt(max(fwd["sessions"], 1))
            z = (fwd["pnl_per_day"] - base["pnl_per_day"]) / se if se > 0 else 0
            lvl = "risk" if z < -2 else "watch" if z < -1 else "good"
            f.append((lvl, f"Forward {inr(fwd['pnl_per_day'])}/day against {inr(base['pnl_per_day'])}/day in the backtest ({z:+.1f} standard errors)",
                      "watch below -1, risk below -2 standard errors of the backtest's daily mean"))
        if base["max_drawdown"] is not None and fwd["max_drawdown"] is not None and fwd["max_drawdown"] < base["max_drawdown"]:
            f.append(("risk", f"Forward drawdown {inr(fwd['max_drawdown'])} already exceeds the backtest's worst ({inr(base['max_drawdown'])})",
                      "a new worst drawdown is the classic sign the backtest was optimistic"))
    return {"baseline": base, "forward": fwd, "started": ts, "equity": b.assign(equity=b["pnl"].cumsum())[["date", "equity"]],
            "findings": [{"level": x, "headline": y, "rule": z} for x, y, z in f]}
