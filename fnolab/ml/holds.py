"""Multi-day trades: defined-risk structures held to expiry, and a strangle held overnight.

WRITTEN DOWN ON 24 DEC 2026, BEFORE ANY OF THESE WAS RUN and before any further breakdown of the earlier results
(by days to expiry, by year before 2021, by cost level) was looked at. Nothing below may be changed after a run;
a changed strike rule, entry day, time or leg is a new trial and must be logged as one.

Why these: published work on NIFTY (Bhat, Pandey & Rao 2024) and on the S&P 500 (Muravyev & Ni 2020) finds option
sellers are paid for holding overnight, not during the session, and a four-leg structure opened and closed every
day pays roughly ten times the charges of one held for the week.

Family "defined_risk_hold" (two specs):
    condor_hold      09:20 on the session four trading days before the nearest weekly expiry (three, if the fourth
                     was not available because the previous position was still open): SELL the 0.20-delta call and
                     put, BUY the 0.10-delta call and put. No stops. Held until the exchange settles it at expiry.
    put_spread_hold  same entry and hold: SELL the 0.20-delta put, BUY the 0.10-delta put.

Family "overnight_strangle" (one spec):
    overnight_strangle  15:20 on every weekday that is not the nearest expiry's own day: SELL the 0.20-delta call
                        and put of the nearest weekly expiry. No stops. Closed at 09:20 the next session.

Common: NIFTY, one lot per leg, the app's usual fills (next minute's open, 0.5% slippage) and each date's own
charges and lot size, 11 Feb 2019 (first weekly options) to 31 Dec 2025, run as ONE continuous backtest (positions
cross year ends, so the per-year checkpoints used for the intraday labels do not apply).

Scoring, fixed in advance:
    * the daily marked-to-market net P&L of every session (flat days count as zero)
    * headline window 23 Feb 2021 to 31 Dec 2025, the same days the intraday entries were judged on; the earlier
      part (which includes March 2020) is reported next to it, never used to choose
    * "candidate" needs all of: net profit in the headline window; still net positive when every charge and all
      slippage is doubled; deflated Sharpe ratio of at least 0.95 counting every trial in the registry
    * the overnight strangle has unlimited risk and its worst night is reported with it; passing would make it a
      research finding, not something sized for a small account
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from fnolab import ml
from fnolab.ml import models, registry

START, END = date(2019, 2, 11), ml.DEV_END
HEADLINE_START = date(2021, 2, 23)
DSR_BAR = 0.95

_COMMON = {"underlying": ml.UNDERLYING, "capital": 250000, "slippage_pct": 0.5, "costs": True,
           "fill": {"model": "flat", "min_ticks": 1},
           "overall": {"sl_rupees": None, "target_rupees": None, "move_sl_to_cost": False},
           "sizing": {"mode": "fixed", "fraction": 0.8, "rupees": 5000}}
_WD = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def _leg(side: str, cp: str, delta: float) -> dict:
    return {"side": side, "type": cp, "expiry": "weekly", "strike": {"by": "delta", "value": delta}, "lots": 1,
            "sl_pct": None, "target_pct": None, "trail_pct": None, "reentries": 0}


_HOLD_ENTRY = {"time": "09:20", "weekdays": _WD, "dte": [4, 3], "until": None, "conditions": [], "skip_event_days": False}
SPECS: dict[str, dict] = {
    "condor_hold": {
        "label": "Iron condor held to expiry", "family": "defined_risk_hold", "defined_risk": True,
        "describe": "Sell the 0.20-delta call and put, buy the 0.10-delta wings, four sessions before the weekly expiry; "
                    "hold until it settles.",
        "spec": {**_COMMON, "name": "Iron condor held to expiry", "entry": _HOLD_ENTRY,
                 "exit": {"hold": "expiry", "time": "15:15", "dte": 0},
                 "legs": [_leg("SELL", "CE", 0.20), _leg("SELL", "PE", 0.20), _leg("BUY", "CE", 0.10), _leg("BUY", "PE", 0.10)]}},
    "put_spread_hold": {
        "label": "Put credit spread held to expiry", "family": "defined_risk_hold", "defined_risk": True,
        "describe": "Sell the 0.20-delta put and buy the 0.10-delta put four sessions before the weekly expiry; hold "
                    "until it settles.",
        "spec": {**_COMMON, "name": "Put credit spread held to expiry", "entry": _HOLD_ENTRY,
                 "exit": {"hold": "expiry", "time": "15:15", "dte": 0},
                 "legs": [_leg("SELL", "PE", 0.20), _leg("BUY", "PE", 0.10)]}},
    "overnight_strangle": {
        "label": "Strangle held overnight", "family": "overnight_strangle", "defined_risk": False,
        "describe": "Sell the 0.20-delta call and put at 15:20 (not on expiry day) and buy them back at 09:20 the next "
                    "session.",
        "spec": {**_COMMON, "name": "Strangle held overnight",
                 "entry": {"time": "15:20", "weekdays": _WD, "dte": list(range(1, 16)), "until": None, "conditions": [],
                           "skip_event_days": False},
                 "exit": {"hold": "positional", "time": "09:20", "dte": 99},
                 "legs": [_leg("SELL", "CE", 0.20), _leg("SELL", "PE", 0.20)]}},
}


def results_path():
    return ml.ML_DIR / "holds_results.json"


def parts_dir():
    return ml.ML_DIR / "holds_parts"


def run_one(key: str, start: date = START, end: date = END):
    """One continuous backtest. Returns the engine's Result."""
    from fnolab.backtest.runner import run_spec

    registry.check_slice(start, end, "run a multi-day trade")
    return run_spec({**SPECS[key]["spec"], "start": str(start), "end": str(end)})


SLIP = 0.005   # the engine's flat slippage per side; used only to estimate what doubling it would cost


def _window(daily: pd.DataFrame, a: date, b: date) -> pd.Series:
    d = pd.to_datetime(daily["date"])
    return daily.loc[(d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b)), "pnl"].astype(float).reset_index(drop=True)


def _stats(p: pd.Series) -> dict:
    if len(p) == 0:
        return {"days": 0}
    eq = p.cumsum()
    sd = float(p.std(ddof=1))
    return {"days": int(len(p)), "net": float(p.sum()), "sharpe_daily": float(p.mean() / sd) if sd > 0 else None,
            "sharpe_annual": float(p.mean() / sd * 252 ** 0.5) if sd > 0 else None, "worst_day": float(p.min()),
            "best_day": float(p.max()), "max_drawdown": float((eq - eq.cummax()).min()),
            "cvar_99": float(p[p <= p.quantile(0.01)].mean())}


def _extra_cost(trades: pd.DataFrame, a: date, b: date) -> float:
    """What doubling every charge and the slippage would take away, for trades closed in the window. Slippage is
    estimated as 0.5% of the fill price on each traded side; a leg settled by the exchange pays none on its exit."""
    t = trades[(pd.to_datetime(trades["exit_time"]) >= pd.Timestamp(a)) & (pd.to_datetime(trades["exit_time"]) < pd.Timestamp(b) + pd.Timedelta(days=1))]
    traded_exit = ~t["exit_reason"].astype(str).str.contains("settle")
    slip = SLIP * (t["entry_price"] + t["exit_price"].where(traded_exit, 0.0)) * t["qty"]
    return float(t["costs"].sum() + slip.sum())


def build(keys=None, log=print) -> dict:
    """Run each spec once (stored runs are reused), log one trial each, and write holds_results.json."""
    keys = list(keys or SPECS)
    parts_dir().mkdir(parents=True, exist_ok=True)
    out = json.loads(results_path().read_text()) if results_path().exists() else {"entries": {}}
    runs = {}
    for k in keys:
        h = registry.spec_hash(SPECS[k]["spec"])
        dp, tp = parts_dir() / f"{k}_{h}.daily.parquet", parts_dir() / f"{k}_{h}.trades.parquet"
        if not (dp.exists() and tp.exists()):
            r = run_one(k)
            r.daily.to_parquet(dp)
            r.trades.to_parquet(tp)
            (parts_dir() / f"{k}_{h}.warnings.json").write_text(json.dumps(sorted(set(map(str, r.warnings)))))
        runs[k] = (pd.read_parquet(dp), pd.read_parquet(tp), h)
        daily = runs[k][0]
        head = _window(daily, HEADLINE_START, END)
        t = registry.trials()
        hit = t[(t["name"] == k) & (t["spec_hash"] == h)] if len(t) else t
        if len(hit):
            tid = int(hit["id"].iloc[0])
        else:
            s = _stats(head)
            tid = registry.log_trial("template", SPECS[k]["family"], k, SPECS[k]["spec"], START, END,
                                     {"sharpe_daily": s.get("sharpe_daily"), "days": s["days"], "net_pnl": s.get("net"),
                                      "max_drawdown": s.get("max_drawdown"), "trades": int(len(runs[k][1])), "window": str(HEADLINE_START)})
            log(f"{k}: logged as trial {tid}")
    sharpes = registry.trial_sharpes()
    for k in keys:
        daily, trades, h = runs[k]
        head, early = _window(daily, HEADLINE_START, END), _window(daily, START, date(2021, 2, 22))
        hs = _stats(head)
        extra = _extra_cost(trades, HEADLINE_START, END)
        dsr = models.deflated(head.to_numpy(float), sharpes)
        net2 = hs["net"] - extra
        cand = bool(hs["net"] > 0 and net2 > 0 and dsr and dsr["dsr"] >= DSR_BAR)
        d = pd.to_datetime(daily["date"])
        m20 = daily.loc[(d >= "2020-03-01") & (d <= "2020-03-31"), "pnl"]
        groups = trades.groupby("group")
        per_trade = groups["net_pnl"].sum()
        out["entries"][k] = {
            "label": SPECS[k]["label"], "family": SPECS[k]["family"], "describe": SPECS[k]["describe"],
            "defined_risk": SPECS[k]["defined_risk"], "spec_hash": h, "headline": hs, "early": _stats(early),
            "march_2020": {"net": float(m20.sum()), "worst_day": float(m20.min()) if len(m20) else None},
            "costs_headline": float(trades.loc[pd.to_datetime(trades["exit_time"]) >= pd.Timestamp(HEADLINE_START), "costs"].sum()),
            "net_at_double_costs": net2, "deflated": dsr, "candidate": cand,
            "positions": int(groups.ngroups), "win_rate": float((per_trade > 0).mean()), "worst_position": float(per_trade.min()),
            "peak_margin": float(daily["margin"].max()) if "margin" in daily else None,
            "margin_over_capital_share": float((daily["margin"] > 250000).mean()) if "margin" in daily else None,
            "by_year": {str(y): float(v) for y, v in daily.groupby(d.dt.year)["pnl"].sum().items()},
            "equity": [{"date": str(a.date()), "pnl": float(b)} for a, b in zip(d, daily["pnl"])],
        }
    out["window"] = {"start": str(START), "end": str(END), "headline_start": str(HEADLINE_START)}
    out["trials"] = registry.count()
    results_path().write_text(json.dumps(out, default=str))
    return out


def results() -> dict | None:
    return json.loads(results_path().read_text()) if results_path().exists() else None
