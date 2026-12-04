"""Statistics built on saved runs and sweeps: the combined book's Greeks, and cross-validation."""
from __future__ import annotations

import json

import pandas as pd
import yaml
from fastapi import APIRouter, HTTPException

from fnolab.api import jobs
from fnolab.api.serial import clean
from fnolab.backtest import research, robust

router = APIRouter()


@router.get("/api/runs/greeks")
def runs_greeks(ids: str, max_delta: float | None = None, max_vega: float | None = None):
    """End-of-day net delta and vega of the picked runs held together. Reporting only."""
    from fnolab.api.app import _result_dir  # late import: app includes this router

    if (max_delta is not None and max_delta < 0) or (max_vega is not None and max_vega < 0):
        raise HTTPException(422, "Limits must be zero or more.")
    runs = []
    for run_id in [x for x in ids.split(",") if x][:6]:
        d, _ = _result_dir(run_id)
        spec = yaml.safe_load((d / "spec.yaml").read_text())
        name = spec.get("name") or run_id
        if any(r["name"] == name for r in runs):
            name = f"{name} ({run_id[-6:]})"
        runs.append({"name": name, "daily": pd.read_parquet(d / "daily.parquet")})
    if not runs:
        raise HTTPException(422, "Pick at least one run.")
    return clean(research.book_greeks(runs, max_delta, max_vega))


@router.get("/api/sweeps/{job_id}/cpcv")
def sweep_cpcv(job_id: str, groups: int = 10, embargo: int = 0):
    d = jobs.job_path(job_id)
    if d is None or not (d / "sweep_daily.parquet").exists():
        raise HTTPException(404, "sweep not found")
    if not (4 <= groups <= 16 and 0 <= embargo <= 10):
        raise HTTPException(422, "Use 4 to 16 groups and an embargo of 0 to 10 sessions.")
    job = json.loads((d / "job.json").read_text())
    rows = json.loads((d / "sweep.json").read_text())
    keys = list(job["grid"])
    daily = pd.read_parquet(d / "sweep_daily.parquet").set_index("date")
    labels = [" · ".join(f"{k}={rows[int(c)][k]}" for k in keys) for c in daily.columns]
    c = robust.cpcv(daily, groups=groups, test_groups=2, embargo=embargo)
    return clean({"keys": keys, "settings": labels, "sessions": int(len(daily)), "result": c,
                  "findings": robust.cpcv_findings(c, labels)})
