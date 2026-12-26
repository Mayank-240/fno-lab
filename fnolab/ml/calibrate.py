"""Turns recorded bid/ask quotes into a measured slippage figure and re-reads the short strangle's verdict with it.

The whole verdict on the intraday short strangle rests on slippage: it made money at the 0.5% per side the backtest
assumed and breaks even near 1.9%. Once the quote recorder has run, this replaces the assumption with a measurement.

Fixed on 25 Dec 2026, before any quote was recorded:
    measured slippage  half the median quoted spread, as % of the mid price, per traded side: the cost of taking
                       the other side's price instead of the mid. Near expiry only, the "OTM 3-5" strikes (where a
                       1%-out strangle sits), the mean of the 09:20 and 15:15 readings.
    stress slippage    the same with the 90th-percentile spread in place of the median (in ticks, converted at the
                       median premium implied by the median spread).
    minimum            MIN_DAYS recorded days at both times; fewer gives no reading.
    reading            the strangle's stored gross (before slippage) and charges on the unseen days, with slippage
                       rescaled linearly from 0.5% to the measured figure. Charges are not changed.
    verdict            "survives" if net is positive at the measured AND the stress slippage; "marginal" if only
                       at the measured; "fails" otherwise.
This reads no outcomes after 2025 and fits nothing. It is a re-reading of a stored result, not a new trial. The
quotes are from late 2026 onward and are applied to 2021-2025 trades, so it assumes spreads then were no wider than
now; with lot sizes and rules changed since, that is an assumption, not a fact.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from fnolab import ml

MIN_DAYS = 10
BUCKET, RANK, TIMES = "OTM 3-5", "near", ("09:20", "15:15")
ASSUMED_PCT = 0.5


def path():
    return ml.ML_DIR / "calibration.json"


def measure(table: pd.DataFrame) -> dict:
    """Measured and stress slippage (% of premium per side) from quotes.spread_table()."""
    t = table[(table["expiry_rank"] == RANK) & (table["moneyness"] == BUCKET) & table["time"].isin(TIMES)] if len(table) else table
    if len(t) < len(TIMES) or t["days"].min() < MIN_DAYS:
        return {"ready": False, "days": int(t["days"].min()) if len(t) == len(TIMES) else 0, "needed": MIN_DAYS}
    half = t["median_spread_pct_mid"].astype(float) / 2
    ratio = t["p90_spread_ticks"].astype(float) / t["median_spread_ticks"].astype(float).replace(0, np.nan)
    return {"ready": True, "days": int(t["days"].min()), "needed": MIN_DAYS, "measured_pct": float(half.mean()),
            "stress_pct": float((half * ratio.fillna(1.0)).mean()),
            "by_time": {r.time: {"half_spread_pct": float(r.median_spread_pct_mid) / 2, "median_ticks": float(r.median_spread_ticks),
                                 "p90_ticks": float(r.p90_spread_ticks), "n": int(r.n)} for r in t.itertuples()}}


def reread(m: dict, costs: dict) -> dict:
    """costs: rescore's out-of-sample block for the short strangle (gross_before_slippage, charges, slippage)."""
    out = {**m, "assumed_pct": ASSUMED_PCT, "breakeven_pct": costs.get("breakeven_slippage_pct")}
    if not m.get("ready"):
        return {**out, "verdict": "no reading yet"}
    base = costs["gross_before_slippage"] - costs["charges"]
    net = {k: float(base - costs["slippage"] * m[k] / ASSUMED_PCT) for k in ("measured_pct", "stress_pct")}
    out.update(net_at_measured=net["measured_pct"], net_at_stress=net["stress_pct"], net_at_assumed=float(base - costs["slippage"]),
               verdict="survives" if min(net.values()) > 0 else ("marginal" if net["measured_pct"] > 0 else "fails"))
    return out


def build(log=print) -> dict:
    from fnolab.data import quotes

    rp = ml.ML_DIR / "rescore.json"
    if not rp.exists():
        return {"verdict": "no reading yet", "ready": False, "why": "the re-scoring has not been built"}
    costs = json.loads(rp.read_text())["templates"]["short_strangle"]["costs"]["oos"]
    out = reread(measure(quotes.spread_table()), costs)
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    path().write_text(json.dumps(out))
    log(f"slippage calibration: {out['verdict']} ({out.get('days', 0)} of {MIN_DAYS} recorded days)")
    return out


def results() -> dict | None:
    return json.loads(path().read_text()) if path().exists() else None
