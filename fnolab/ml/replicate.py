"""Replication on another index, unchanged.

Fixed on 24 Dec 2026 before running: the two entries that were net positive on NIFTY's unseen days (the intraday
short strangle and the put credit spread held to expiry) are run with the SAME spec on SENSEX, changing only the
underlying. BANKNIFTY cannot be used: its weekly options ended in November 2024 and the minute archive for it starts
in 2025. SENSEX minute data starts in mid-2025, so this covers only the part of 2025 that exists (about 130
sessions); 2026 stays locked. At that length the result can move the picture only if it is strongly negative: the
standard error of an annual Sharpe ratio over half a year is about 1.4.
"""
from __future__ import annotations

import json
from datetime import date

import pandas as pd

from fnolab import ml
from fnolab.ml import holds, labels, registry

UNDERLYING = "SENSEX"
ENTRIES = {"short_strangle": lambda: labels.TEMPLATES["short_strangle"]["spec"],
           "put_spread_hold": lambda: holds.SPECS["put_spread_hold"]["spec"]}


def path():
    return ml.ML_DIR / "replication.json"


def build(log=print) -> dict:
    from fnolab.backtest.runner import run_spec
    from fnolab.data import minute

    days = [d for d in minute.trading_days(UNDERLYING) if d <= ml.DEV_END]
    start, end = days[0], days[-1]
    registry.check_slice(start, end, "replicate")
    out = {"underlying": UNDERLYING, "start": str(start), "end": str(end), "entries": {}}
    for k, get in ENTRIES.items():
        spec = {**get(), "underlying": UNDERLYING, "name": f"{k} on {UNDERLYING}"}
        r = run_spec({**spec, "start": str(start), "end": str(end)})
        p = r.daily["pnl"].astype(float)
        sd = float(p.std(ddof=1)) if len(p) > 1 else 0.0
        s = {"days": int(len(p)), "net": float(p.sum()), "sharpe_annual": float(p.mean() / sd * 252 ** 0.5) if sd > 0 else None,
             "sharpe_daily": float(p.mean() / sd) if sd > 0 else None, "worst_day": float(p.min()) if len(p) else None,
             "costs": float(r.trades["costs"].sum()) if len(r.trades) else 0.0, "legs": int(len(r.trades)),
             "warnings": sorted(set(map(str, r.warnings)))[:6]}
        t = registry.trials()
        h = registry.spec_hash(spec)
        if not len(t[(t["name"] == spec["name"]) & (t["spec_hash"] == h)]):
            registry.log_trial("baseline", "replication", spec["name"], spec, start, end,
                               {"sharpe_daily": s["sharpe_daily"], "days": s["days"], "net_pnl": s["net"]})
        out["entries"][k] = s
        log(f"{k} on {UNDERLYING}: {s['days']} sessions, net {s['net']:,.0f}, annual Sharpe {s['sharpe_annual']}")
    path().write_text(json.dumps(out))
    return out


def results() -> dict | None:
    return json.loads(path().read_text()) if path().exists() else None
