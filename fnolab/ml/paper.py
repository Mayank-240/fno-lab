"""Paper forward test: frozen entries followed on new data only.

Fixed on 24 Dec 2026. Nothing here chooses anything; it only watches.

    entries       short_strangle            the intraday short strangle, every day. A pre-declared check found it loses
                                            money when costs are doubled, so it is carried only to measure real costs
                                            against the modelled ones and to see whether it fails outright
                  short_strangle_high_vol   the same days filtered by the frozen "high forecast volatility" rule
                                            (vol_rule.KEY_HIGH), carried as a shadow decision, never re-tuned
                  put_spread_hold           the put credit spread held to expiry (holds.SPECS), the only multi-day
                                            entry still positive when costs are doubled; it was picked for this
                                            list AFTER its backtest was seen, so it is not an independent choice
    starts        PAPER_START, the first session after this file was written. Sessions before it are never read
                  here: 1 Jan to 27 Dec 2026 (ml.HOLDOUT_END) stays locked for the one-off check of a finalist, and
                  everything from PAPER_START on belongs to this forward test and can never serve as that check.
    sessions the day-quality mask rejects (for example a nearest expiry missing from the minute data, where the
    engine would silently trade the next expiry instead) are left out, exactly as in the backtests.
    one lot, the app's usual fills and each date's own charges, exactly as in the backtests.

What it can and cannot say (worked out in the research report): a year of forward data has roughly a one-in-three
chance of detecting a true annual Sharpe of 1.4, so this can show an edge is ABSENT or that costs were understated;
it cannot confirm an edge in under two to three years.

Flags, fixed in advance:
    too_early     fewer than MIN_SESSIONS forward sessions
    below_range   cumulative forward P&L is under the 5th percentile of what the backtest's own days produce over
                  the same number of sessions (block bootstrap, scaled to today's lot size)
    within_range  otherwise
There is no "confirmed" flag.
"""
from __future__ import annotations

import json
from datetime import date, datetime

import numpy as np
import pandas as pd

from fnolab import ml
from fnolab.ml import holds, labels, pipeline, quality, vol_rule

PAPER_START = date(2026, 12, 28)   # 24 Dec was the day of writing; 25 Dec is a market holiday, then a weekend
MIN_SESSIONS = 60
BLOCK, REPS, SEED = 10, 4000, 11
ENTRIES = {
    "short_strangle": {"label": "Short strangle, every day", "source": "template"},
    "short_strangle_high_vol": {"label": "Short strangle, high forecast volatility only (frozen shadow rule)", "source": "rule"},
    "put_spread_hold": {"label": "Put credit spread held to expiry", "source": "hold"},
}


def path():
    return ml.ML_DIR / "paper.json"


def ledger_path():
    return ml.ML_DIR / "paper_decisions.jsonl"


assert PAPER_START > ml.HOLDOUT_END


def _guard(start: date) -> None:
    if start < PAPER_START:
        raise ValueError(f"the paper test never reads sessions before {PAPER_START}")


def _run(spec: dict, start: date, end: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    from fnolab.backtest.runner import run_spec

    _guard(start)
    r = run_spec({**spec, "start": str(start), "end": str(end)})
    return r.daily, r.trades


def _lot_today() -> float:
    from fnolab.reference import rules

    try:
        return float(rules.lot_size(ml.UNDERLYING, PAPER_START))
    except Exception:
        return 65.0


def _history(key: str) -> np.ndarray:
    """The backtest's own daily P&L on the days it was judged on, rescaled from each day's lot size to today's."""
    lot_now = _lot_today()
    if key == "put_spread_hold":
        from fnolab.ml import registry

        hh = registry.spec_hash(holds.SPECS[key]["spec"])
        daily = pd.read_parquet(holds.parts_dir() / f"{key}_{hh}.daily.parquet")
        trades = pd.read_parquet(holds.parts_dir() / f"{key}_{hh}.trades.parquet")
        lots = trades.assign(d=pd.to_datetime(trades["entry_time"]).dt.normalize()).groupby("d")["lot_size"].first()
        d = pd.to_datetime(daily["date"])
        lot = lots.reindex(d, method="ffill").to_numpy(float)
        p = daily["pnl"].to_numpy(float) * lot_now / np.where(np.isfinite(lot) & (lot > 0), lot, lot_now)
        return p[(d >= pd.Timestamp(holds.HEADLINE_START)).to_numpy()]
    res = pipeline.results()["templates"]
    t = res["short_strangle" if key == "short_strangle" else vol_rule.KEY_HIGH]["evaluation"]["predictions"]
    p = pd.DataFrame(t)
    tr = labels.parts("short_strangle")
    tr = tr[0] if isinstance(tr, tuple) else tr
    lots = tr.assign(d=pd.to_datetime(tr["entry_time"]).dt.normalize()).groupby("d")["lot_size"].first()
    lot = lots.reindex(pd.to_datetime(p["date"])).ffill().bfill().to_numpy(float)
    pnl = p["pnl"].to_numpy(float) * (p["taken"].to_numpy(float) if key != "short_strangle" else 1.0)
    return pnl * lot_now / lot


def envelope(hist: np.ndarray, n: int) -> dict:
    """5th, 50th and 95th percentile of cumulative P&L after n sessions, by circular block bootstrap of hist."""
    if n <= 0 or len(hist) < BLOCK * 2:
        return {"p5": None, "p50": None, "p95": None}
    rng = np.random.default_rng(SEED)
    k = int(np.ceil(n / BLOCK))
    starts = rng.integers(0, len(hist), size=(REPS, k))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]) % len(hist)
    tot = hist[idx].reshape(REPS, -1)[:, :n].sum(axis=1)
    return {"p5": float(np.percentile(tot, 5)), "p50": float(np.percentile(tot, 50)), "p95": float(np.percentile(tot, 95))}


def _record_decisions(dec: pd.Series) -> None:
    """Append-only note of each forward session's rule decision, written the first time it is seen."""
    seen = set()
    if ledger_path().exists():
        seen = {json.loads(line)["date"] for line in ledger_path().read_text().splitlines() if line.strip()}
    with ledger_path().open("a") as f:
        for d, v in dec.items():
            if str(d.date()) not in seen and np.isfinite(v):
                f.write(json.dumps({"date": str(d.date()), "rule": vol_rule.KEY_HIGH, "take": bool(v == 1),
                                    "recorded_at": datetime.now().isoformat(timespec="seconds")}) + "\n")


def update(log=print) -> dict:
    """Bring the paper test up to the latest session held. Safe to run any number of times."""
    from fnolab.data import minute

    days = [d for d in minute.trading_days(ml.UNDERLYING) if d >= PAPER_START]
    out = {"start": str(PAPER_START), "updated_at": datetime.now().isoformat(timespec="seconds"), "sessions": len(days),
           "min_sessions": MIN_SESSIONS, "entries": {}}
    q = quality.table()
    bad = set(q.loc[~q["ok"], "d"].dt.date)
    if days:
        end = days[-1]
        sd, _ = _run(labels.TEMPLATES["short_strangle"]["spec"], PAPER_START, end)
        hd, _ = _run(holds.SPECS["put_spread_hold"]["spec"], PAPER_START, end)
        rv = pipeline.realised_series()
        from fnolab.ml import features

        dec = vol_rule.decisions(rv, features.table().set_index("d")["f_vix"], "above")["take"]
        dec = dec[dec.index >= pd.Timestamp(PAPER_START)]
        _record_decisions(dec)
        s = sd.assign(d=pd.to_datetime(sd["date"])).set_index("d")["pnl"].astype(float)
        series = {"short_strangle": s, "short_strangle_high_vol": s * dec.reindex(s.index).fillna(0.0),
                  "put_spread_hold": hd.assign(d=pd.to_datetime(hd["date"])).set_index("d")["pnl"].astype(float)}
    else:
        series = {k: pd.Series(dtype=float) for k in ENTRIES}
    for k, meta in ENTRIES.items():
        raw = series[k]
        keep = np.array([d.date() not in bad for d in raw.index], dtype=bool) if len(raw) else np.array([], dtype=bool)
        p = raw[keep] if k != "put_spread_hold" else raw      # a multi-day position cannot drop single days; they are counted below
        hist = _history(k)
        env = envelope(hist, len(p))
        total = float(p.sum()) if len(p) else 0.0
        flag = "too_early" if len(p) < MIN_SESSIONS else ("below_range" if env["p5"] is not None and total < env["p5"] else "within_range")
        out["entries"][k] = {"label": meta["label"], "sessions": int(len(p)), "net": total, "flag": flag, "expected": env,
                             "unusable_sessions": int(sum(d.date() in bad for d in raw.index)),
                             "backtest_mean_per_session": float(hist.mean()),
                             "daily": [{"date": str(d.date()), "pnl": float(v)} for d, v in p.items()]}
        log(f"paper {k}: {len(p)} sessions, net {total:,.0f}, {flag}")
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    path().write_text(json.dumps(out))
    return out


def results() -> dict | None:
    return json.loads(path().read_text()) if path().exists() else None
