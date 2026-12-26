"""Per-day outcome labels from a small fixed set of NIFTY option templates entered at 09:20.

Each template is run once over the development slice through the app's own backtester (runner.run_spec), in
calendar-year chunks with one checkpoint per (template, chunk), so an interrupted build resumes where it stopped.
Every template build of a slice is one trial in the registry, logged once: rebuilding the same spec over the same
slice (from checkpoints or with force=True) does not log again. A change of charges table (cost_version) re-runs
the chunks but is not a new trial, because the strategy tried is the same.

Output: ml.ML_DIR / "labels_NIFTY.parquet", long form, one row per (session, template):
    d, template, pnl (net rupees), gross, costs, traded (at least one fill), ok (quality mask), margin (peak estimate),
    legs (fills that day), pnl_today_costs (same fills re-costed at the charges in force on COSTS_ASOF).

Statistics in summary() and in the logged trial use one day population: sessions that are ok AND traded, the
same days wide() leaves non-NaN. sharpe_daily = mean / std of those days' net P&L, not annualised.

Things the labels inherit from the engine and data rather than choose:
  * "weekly" means the nearest listed expiry. NIFTY weekly options start in February 2019, so 2018 to early 2019
    trades the monthly contract (up to ~34 calendar days out), a different strategy in all but name.
  * Lot sizes are the contract's own (75, 50, 25, 75, 65 over the years), so rupee P&L is not comparable across
    years without scaling; before 2024 the size comes from reference/lots.yaml (lot_source 'fallback').
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date

import numpy as np
import pandas as pd

from fnolab import config, ml
from fnolab.backtest.runner import run_spec
from fnolab.ml import quality, registry
from fnolab.reference import rules

WORKERS = 4                      # build processes; 1 runs everything in this process
COSTS_ASOF: date | None = None   # date whose charges give pnl_today_costs; None = today
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def _leg(side: str, cp: str, by: str = "atm", value: float = 0, sl_pct: float | None = None) -> dict:
    return {"side": side, "type": cp, "expiry": "weekly", "strike": {"by": by, "value": value}, "lots": 1,
            "sl_pct": sl_pct, "target_pct": None, "trail_pct": None, "reentries": 0}


def _spec(name: str, legs: list[dict]) -> dict:
    """A complete run_spec dict without start/end. Every field is explicit so the spec hash cannot drift when the
    app's defaults change."""
    return {
        "name": name, "underlying": ml.UNDERLYING, "capital": 250000, "slippage_pct": 0.5, "costs": True,
        "fill": {"model": "flat", "min_ticks": 1},
        "entry": {"time": ml.ENTRY_TIME, "weekdays": list(WEEKDAYS), "dte": None, "until": None, "conditions": [],
                  "skip_event_days": False},
        "exit": {"hold": "intraday", "time": "15:15", "dte": 0},
        "legs": legs,
        "overall": {"sl_rupees": None, "target_rupees": None, "move_sl_to_cost": False},
        "sizing": {"mode": "fixed", "fraction": 0.8, "rupees": 5000},
    }


TEMPLATES: dict[str, dict] = {
    "short_straddle": {
        "label": "Short straddle 09:20", "family": "short_premium", "defined_risk": False,
        "describe": "Sell the at-the-money call and put at 09:20 with a 25% stop on each leg; flat by 15:15.",
        "spec": _spec("ML short straddle 09:20", [_leg("SELL", "CE", sl_pct=25), _leg("SELL", "PE", sl_pct=25)]),
    },
    "short_strangle": {
        "label": "Short strangle 1% OTM 09:20", "family": "short_premium", "defined_risk": False,
        "describe": "Sell a call and a put about 1% out of the money at 09:20 with a 50% stop on each leg; flat by 15:15.",
        "spec": _spec("ML short strangle 09:20", [_leg("SELL", "CE", "pct_otm", 1, 50), _leg("SELL", "PE", "pct_otm", 1, 50)]),
    },
    "iron_fly": {
        "label": "Iron fly 09:20", "family": "short_premium", "defined_risk": True,
        "describe": "Sell the at-the-money straddle and buy wings about 2% out of the money at 09:20, no stops; flat by 15:15.",
        "spec": _spec("ML iron fly 09:20", [_leg("SELL", "CE"), _leg("SELL", "PE"),
                                            _leg("BUY", "CE", "pct_otm", 2), _leg("BUY", "PE", "pct_otm", 2)]),
    },
    "iron_condor": {
        "label": "Iron condor 09:20", "family": "short_premium", "defined_risk": True,
        "describe": "Sell a 1% out-of-the-money strangle and buy wings about 2% out at 09:20, no stops; flat by 15:15.",
        "spec": _spec("ML iron condor 09:20", [_leg("SELL", "CE", "pct_otm", 1), _leg("SELL", "PE", "pct_otm", 1),
                                               _leg("BUY", "CE", "pct_otm", 2), _leg("BUY", "PE", "pct_otm", 2)]),
    },
    "long_straddle": {
        "label": "Long straddle 09:20", "family": "long_premium", "defined_risk": True,
        "describe": "Buy the at-the-money call and put at 09:20, no stops; flat by 15:15 (mirror image of the short straddle).",
        "spec": _spec("ML long straddle 09:20", [_leg("BUY", "CE"), _leg("BUY", "PE")]),
    },
    "bull_put_spread": {
        "label": "Bull put spread 09:20", "family": "put_credit_spread", "defined_risk": True,
        "describe": "Sell a put about 0.5% out of the money and buy one about 1.5% out at 09:20, no stops; flat by 15:15.",
        "spec": _spec("ML bull put spread 09:20", [_leg("SELL", "PE", "pct_otm", 0.5), _leg("BUY", "PE", "pct_otm", 1.5)]),
    },
}

COLUMNS = ["d", "template", "pnl", "gross", "costs", "traded", "ok", "margin", "legs", "pnl_today_costs"]


# ---------------------------------------------------------------- paths


def path(name: str = ml.UNDERLYING):
    return ml.ML_DIR / f"labels_{name}.parquet"


def _parts_dir(key: str, h: str, cv: str):
    return ml.ML_DIR / "labels_parts" / key / f"{h}_{cv}"


def _chunks(start: date, end: date) -> list[tuple[date, date]]:
    return [(max(start, date(y, 1, 1)), min(end, date(y, 12, 31))) for y in range(start.year, end.year + 1)]


# ---------------------------------------------------------------- one chunk


def _run_chunk(spec: dict, cs: date, ce: date) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Backtest one chunk; returns (day rows, trades, warnings). Module-level so a process pool can pickle it."""
    res = run_spec({**spec, "start": str(cs), "end": str(ce)})
    daily, trades = res.daily, res.trades
    if daily.empty:
        days = pd.DataFrame(columns=["d", "pnl", "margin", "open_positions"])
    else:
        days = daily[["date", "pnl", "margin", "open_positions"]].rename(columns={"date": "d"})
    if len(days) and (days["open_positions"] > 0).any():
        raise RuntimeError(f"{spec.get('name')}: an intraday template carried a position overnight")
    if len(trades):
        t = trades.assign(d=trades["entry_time"].dt.normalize())
        per = t.groupby("d").agg(gross=("gross_pnl", "sum"), costs=("costs", "sum"), legs=("id", "count"))
        days = days.merge(per.reset_index(), on="d", how="left")
    else:
        days = days.assign(gross=np.nan, costs=np.nan, legs=np.nan)
    days["traded"] = days["legs"].fillna(0) > 0
    days[["gross", "costs", "legs"]] = days[["gross", "costs", "legs"]].fillna(0.0)
    bad = (days["pnl"] - (days["gross"] - days["costs"])).abs() > 0.01
    if bad.any():
        raise RuntimeError(f"{spec.get('name')}: daily P&L != gross - costs on {days.loc[bad, 'd'].dt.date.tolist()[:5]}")
    return days.drop(columns="open_positions"), trades, dict(res.warnings)


def _save_part(key: str, h: str, cv: str, cs: date, ce: date, days, trades, warnings) -> None:
    d = _parts_dir(key, h, cv)
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{cs}_{ce}"
    for frame, suffix in ((days, "days"), (trades, "trades")):
        tmp = d / f".{stem}.{suffix}.parquet.tmp"
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, d / f"{stem}.{suffix}.parquet")
    meta = {"template": key, "spec_hash": h, "cost_version": cv, "start": str(cs), "end": str(ce), "warnings": warnings}
    tmp = d / f".{stem}.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, d / f"{stem}.json")   # written last: its presence marks the part complete


def _load_part(key: str, h: str, cv: str, cs: date, ce: date):
    d = _parts_dir(key, h, cv)
    stem = f"{cs}_{ce}"
    js = d / f"{stem}.json"
    if not js.exists():
        return None
    meta = json.loads(js.read_text())
    if (meta.get("spec_hash"), meta.get("cost_version"), meta.get("start"), meta.get("end")) != (h, cv, str(cs), str(ce)):
        return None
    try:
        return (pd.read_parquet(d / f"{stem}.days.parquet"), pd.read_parquet(d / f"{stem}.trades.parquet"),
                meta.get("warnings") or {})
    except Exception:
        return None


# ---------------------------------------------------------------- re-costing


def recost(trades: pd.DataFrame, on: date | None = None) -> pd.Series:
    """Each leg's total charges as if every fill had happened under the charges in force on `on` (None = each
    trade's own date, which reproduces the engine's `costs` column). Indexed like `trades`."""
    exch = config.UNDERLYINGS[ml.UNDERLYING]["exchange"]
    out = []
    for r in trades.itertuples(index=False):
        when = on or r.entry_time.date()
        side = 1 if r.side == "BUY" else -1
        kind = "FUT" if r.type == "FUT" else "OPT"
        c = sum(rules.trade_charges(exch, kind, side, float(r.entry_price), int(r.qty), when).values())
        if r.exit_reason == "expiry settlement":
            if kind == "OPT":
                c += sum(rules.exercise_charges(side, float(r.exit_price), int(r.qty), when, exch).values())
        elif r.exit_reason != "still open at end of test":   # stops, targets, time exits: charged at the fill
            c += sum(rules.trade_charges(exch, kind, -side, float(r.exit_price), int(r.qty), when).values())
        out.append(c)
    return pd.Series(out, index=trades.index, dtype=float)


# ---------------------------------------------------------------- statistics


def _max_dd(pnl: pd.Series) -> float:
    eq = pnl.cumsum()
    return float((eq - eq.cummax().clip(lower=0)).min()) if len(eq) else 0.0


def _stats(pnl: pd.Series) -> dict:
    sd = float(pnl.std()) if len(pnl) > 1 else float("nan")
    mean = float(pnl.mean()) if len(pnl) else float("nan")
    sh = mean / sd if sd and np.isfinite(sd) and sd > 0 else float("nan")
    return {"days": int(len(pnl)), "net_pnl": float(pnl.sum()), "mean": mean, "std": sd, "sharpe_daily": sh,
            "sharpe_annual": sh * np.sqrt(252) if np.isfinite(sh) else float("nan"),
            "hit_rate": float((pnl > 0).mean()) if len(pnl) else float("nan"),
            "worst_day": float(pnl.min()) if len(pnl) else float("nan"), "max_drawdown": _max_dd(pnl)}


def _trial_metrics(rows: pd.DataFrame, trades: pd.DataFrame) -> dict:
    use = rows[rows["ok"] & rows["traded"]].sort_values("d")
    s = _stats(use["pnl"])
    return {"sharpe_daily": s["sharpe_daily"], "days": s["days"], "net_pnl": s["net_pnl"],
            "max_drawdown": s["max_drawdown"], "trades": int(trades[["group"]].assign(d=trades["entry_time"].dt.normalize()).drop_duplicates().shape[0])
            if len(trades) else 0,   # group ids restart in every chunk, so an entry is (day, group)
            "mean": s["mean"], "std": s["std"], "hit_rate": s["hit_rate"], "worst_day": s["worst_day"],
            "sessions": int(len(rows)), "traded_days": int(rows["traded"].sum()),
            "population": "ok & traded sessions"}


# ---------------------------------------------------------------- build


def _find_trial(key: str, h: str, start: date, end: date) -> int | None:
    t = registry.trials(kind="template")
    if not len(t):
        return None
    hit = t[(t["name"] == key) & (t["spec_hash"] == h) & (t["start"] == str(start)) & (t["end"] == str(end))]
    return int(hit["id"].iloc[0]) if len(hit) else None


def build(keys=None, start=ml.DEV_START, end=ml.DEV_END, log=print, force: bool = False) -> pd.DataFrame:
    """Run the templates over [start, end] (resuming from checkpoints), log one trial per template and slice,
    and write labels_NIFTY.parquet. Returns the long table for the templates built."""
    start, end = registry._as_date(start), registry._as_date(end)
    registry.check_slice(start, end, "build labels")
    keys = list(TEMPLATES) if keys is None else list(keys)
    unknown = [k for k in keys if k not in TEMPLATES]
    if unknown:
        raise KeyError(f"unknown templates {unknown}; choose from {list(TEMPLATES)}")
    cv = registry.cost_version()
    hashes = {k: registry.spec_hash(TEMPLATES[k]["spec"]) for k in keys}
    chunks = _chunks(start, end)

    todo = [(k, cs, ce) for k in keys for cs, ce in chunks
            if force or _load_part(k, hashes[k], cv, cs, ce) is None]
    if todo:
        log(f"labels: running {len(todo)} chunk(s) of {len(keys) * len(chunks)}")
        if WORKERS > 1 and len(todo) > 1:
            with ProcessPoolExecutor(min(WORKERS, len(todo))) as ex:
                futs = {ex.submit(_run_chunk, TEMPLATES[k]["spec"], cs, ce): (k, cs, ce) for k, cs, ce in todo}
                for f in as_completed(futs):   # each part is saved as soon as it finishes
                    k, cs, ce = futs[f]
                    _save_part(k, hashes[k], cv, cs, ce, *f.result())
                    log(f"  {k} {cs}..{ce} done")
        else:
            for k, cs, ce in todo:
                _save_part(k, hashes[k], cv, cs, ce, *_run_chunk(TEMPLATES[k]["spec"], cs, ce))
                log(f"  {k} {cs}..{ce} done")

    q = quality.table()
    okmap = q.assign(d=pd.to_datetime(q["d"]).astype("datetime64[ns]")).set_index("d")["ok"]
    asof = COSTS_ASOF or date.today()
    frames = []
    for k in keys:
        parts = [_load_part(k, hashes[k], cv, cs, ce) for cs, ce in chunks]
        if any(p is None for p in parts):
            raise RuntimeError(f"{k}: a checkpoint is missing after the run")
        days = pd.concat([p[0] for p in parts], ignore_index=True)
        trades = pd.concat([p[1] for p in parts if len(p[1])], ignore_index=True) if any(len(p[1]) for p in parts) else parts[0][1]
        warnings: dict = {}
        for p in parts:
            for w, n in p[2].items():
                warnings[w] = warnings.get(w, 0) + n
        days["d"] = pd.to_datetime(days["d"]).astype("datetime64[ns]")
        if days["d"].duplicated().any():
            raise RuntimeError(f"{k}: duplicate sessions across chunks")
        days["template"] = k
        days["ok"] = days["d"].map(okmap).fillna(False).astype(bool)
        if len(trades):
            t = trades.assign(d=trades["entry_time"].dt.normalize().astype("datetime64[ns]"), now=recost(trades, asof))
            now = t.groupby("d")["now"].sum()
            days["pnl_today_costs"] = days["gross"] - days["d"].map(now).fillna(0.0)
        else:
            days["pnl_today_costs"] = days["pnl"]
        days = days[COLUMNS].sort_values("d").reset_index(drop=True)
        frames.append(days)

        tid = _find_trial(k, hashes[k], start, end)
        if tid is None:
            tid = registry.log_trial(kind="template", family=TEMPLATES[k]["family"], name=k, spec=TEMPLATES[k]["spec"],
                                     start=start, end=end, metrics=_trial_metrics(days, trades))
            log(f"{k}: logged trial {tid}")
        else:
            log(f"{k}: trial {tid} already covers this spec and slice; not logged again")
        if warnings:
            log(f"{k}: engine warnings {warnings}")

    out = pd.concat(frames, ignore_index=True)
    out["traded"] = out["traded"].astype(bool)
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    full = out
    if path().exists():   # keep templates this call did not build
        old = pd.read_parquet(path())
        full = pd.concat([old[~old["template"].isin(keys)], out], ignore_index=True)
    tmp = ml.ML_DIR / f".{path().name}.tmp"
    full.sort_values(["template", "d"]).reset_index(drop=True).to_parquet(tmp, index=False)
    os.replace(tmp, path())
    log(f"labels written to {path()} ({len(full)} rows, re-costed at charges in force on {asof})")
    return out


# ---------------------------------------------------------------- readers


def table() -> pd.DataFrame:
    return pd.read_parquet(path())


def parts(key: str, kind: str = "trades") -> pd.DataFrame | dict:
    """Concatenated checkpoint trades (kind='trades') or summed warnings (kind='warnings') for a template over every
    chunk stored under its current spec and charges table."""
    d = _parts_dir(key, registry.spec_hash(TEMPLATES[key]["spec"]), registry.cost_version())
    metas = sorted(d.glob("*.json")) if d.exists() else []
    if kind == "warnings":
        out: dict = {}
        for m in metas:
            for w, n in (json.loads(m.read_text()).get("warnings") or {}).items():
                out[w] = out.get(w, 0) + n
        return out
    frames = [pd.read_parquet(m.with_name(m.stem + ".trades.parquet")) for m in metas]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def wide(col: str = "pnl") -> pd.DataFrame:
    t = table()
    t = t.assign(v=t[col].where(t["ok"] & t["traded"]))
    return t.pivot(index="d", columns="template", values="v").reindex(columns=[k for k in TEMPLATES if k in set(t["template"])])


def summary() -> pd.DataFrame:
    t = table()
    rows = []
    for k in [k for k in TEMPLATES if k in set(t["template"])]:
        g = t[t["template"] == k]
        use = g[g["ok"] & g["traded"]].sort_values("d")
        s = _stats(use["pnl"])
        row = {"template": k, "sessions": len(g), "traded_days": int(g["traded"].sum()),
               "excluded_days": int((g["traded"] & ~g["ok"]).sum()), **s,
               "net_pnl_today_costs": float(use["pnl_today_costs"].sum()),
               "sharpe_daily_today_costs": _stats(use["pnl_today_costs"])["sharpe_daily"],
               "gross": float(use["gross"].sum()), "costs": float(use["costs"].sum())}
        for y, gy in use.groupby(use["d"].dt.year):
            row[f"sharpe_daily_{y}"] = _stats(gy["pnl"])["sharpe_daily"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("template")
