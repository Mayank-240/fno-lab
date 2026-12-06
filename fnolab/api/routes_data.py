"""Data refresh and the daily-bar (stock F&O) backtest entry points."""
from __future__ import annotations

import json
from datetime import date

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from fnolab.api import jobs
from fnolab.api.serial import clean
from fnolab.backtest import eod_engine
from fnolab.data import refresh, status

router = APIRouter()


def _state_file():
    return jobs.jobs_dir() / "refresh_current.json"


def _current_job() -> str | None:
    try:
        return json.loads(_state_file().read_text())["job_id"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return None


def clear_data_caches() -> None:
    """The server caches data in memory; drop it so a refresh is visible without a restart."""
    import fnolab.analysis.prices as prices
    import fnolab.analysis.stock as stock
    import fnolab.data.minute as minute
    import fnolab.reference.rules as rules

    for mod, names in ((minute, ("spot_frame", "trading_days", "monthly_expiries")),
                       (prices, ("history", "index_history", "symbols", "sectors", "nifty50", "_overrides")),
                       (stock, ("fo_symbols", "fo_history")), (rules, ("_bhav_lots", "_vix"))):
        for n in names:
            fn = getattr(mod, n, None)
            if hasattr(fn, "cache_clear"):
                fn.cache_clear()
    import fnolab.data.span as span

    span.clear_cache()
    import fnolab.data.participants as participants

    for n in dir(participants):
        fn = getattr(participants, n)
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()
    if hasattr(rules, "_index_closes"):
        rules._index_closes.cache_clear()
    # signals: the per-stock frame and the delivery and macro tables behind it
    import importlib

    import fnolab.analysis.signals as signals

    signals.frame.cache_clear()
    for name, fns in (("fnolab.data.delivery", ("history",)), ("fnolab.data.macro", ("_table", "raw"))):
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError:
            continue
        for n in fns:
            fn = getattr(mod, n, None)
            if hasattr(fn, "cache_clear"):
                fn.cache_clear()


def _payload() -> dict:
    job_id = _current_job()
    st = jobs.status(job_id) if job_id else None
    log = ""
    if st:
        d = jobs.job_path(job_id)
        if (d / "log.txt").exists():
            log = "\n".join((d / "log.txt").read_text().splitlines()[-40:])
        if st["status"] != "running" and not (d / "caches_cleared").exists():
            clear_data_caches()
            (d / "caches_cleared").touch()
    last, lag = status.archive_lag_sessions()
    return clean({"job": st, "log": log, "archive_last_day": last, "archive_lag_sessions": lag})


@router.get("/api/refresh")
def get_refresh():
    return _payload()


@router.post("/api/refresh")
def start_refresh():
    job_id = _current_job()
    st = jobs.status(job_id) if job_id else None
    if (st and st["status"] == "running") or refresh.is_locked():
        raise HTTPException(409, "A data refresh is already running.")
    job_id = jobs.start("refresh", {})
    _state_file().write_text(json.dumps({"job_id": job_id}))
    return {"job_id": job_id}


@router.get("/api/eod-underlyings")
def eod_underlyings():
    """Symbols the daily-bar engine can test (anything with futures in the latest NSE F&O file)."""
    return clean(eod_engine.underlyings())


class SpecBody(BaseModel):
    spec: dict


@router.post("/api/eod-backtests")
def start_eod_backtest(body: SpecBody):
    """Start a daily-bar backtest. Results are read through the usual /api/jobs and /api/results."""
    spec = {**body.spec, "data": "eod", "underlying": str(body.spec.get("underlying", "")).upper()}
    known = {u["symbol"]: u for u in eod_engine.underlyings()}
    if spec["underlying"] not in known:
        raise HTTPException(422, "No NSE F&O data for that symbol.")
    try:
        a, b = date.fromisoformat(str(spec["start"])), date.fromisoformat(str(spec["end"]))
    except (KeyError, ValueError):
        raise HTTPException(422, "Start and end must be dates.")
    if a > b:
        raise HTTPException(422, "Start date is after end date.")
    legs = spec.get("legs") or []
    if not legs:
        raise HTTPException(422, "Add at least one leg.")
    for leg in legs:
        if leg.get("type") not in ("CE", "PE", "FUT") or str(leg.get("side", "")).upper() not in ("BUY", "SELL"):
            raise HTTPException(422, "Each leg needs a side (BUY/SELL) and a type (CE/PE/FUT).")
        if leg.get("type") != "FUT" and (leg.get("strike") or {}).get("by", "atm") not in ("atm", "pct_otm"):
            raise HTTPException(422, "The daily engine selects strikes by 'atm' or 'pct_otm' only.")
        if leg.get("expiry", "monthly") not in ("monthly", "next_monthly"):
            raise HTTPException(422, "The daily engine trades monthly expiries only.")
    if spec.get("python"):
        raise HTTPException(422, "Python strategies run on minute data only.")
    return {"job_id": jobs.start("backtest", {"spec": spec})}
