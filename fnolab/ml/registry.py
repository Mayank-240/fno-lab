"""Trial registry and holdout lock.

Every strategy run or model fit whose result anyone looks at is a "trial". The more trials, the better the best one
looks by luck alone, so the count has to be honest: log first, look second. The registry is a small SQLite file
(data/ml/trials.sqlite) and is append-only from this module's point of view.

The holdout lock: dates from ml.HOLDOUT_START on are reserved for one final check of one finalist chosen in
advance. `check_slice` refuses them. Note the lock only covers this package: backtests run by hand in the app have
already looked at 2026, so the holdout is clean for candidates chosen by this pipeline, not for ideas that came
from those manual runs.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import date, datetime

import numpy as np
import pandas as pd

from fnolab import config, ml

KINDS = ("template", "model", "baseline")


class HoldoutLocked(ValueError):
    pass


def db_path():
    return ml.ML_DIR / "trials.sqlite"


def _con() -> sqlite3.Connection:
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path())
    con.execute("""CREATE TABLE IF NOT EXISTS trials (
        id INTEGER PRIMARY KEY AUTOINCREMENT, logged_at TEXT NOT NULL, kind TEXT NOT NULL, family TEXT NOT NULL,
        name TEXT NOT NULL, spec_hash TEXT NOT NULL, spec TEXT NOT NULL, start TEXT NOT NULL, "end" TEXT NOT NULL,
        cost_version TEXT NOT NULL, metrics TEXT NOT NULL, note TEXT NOT NULL DEFAULT '')""")
    con.execute("""CREATE TABLE IF NOT EXISTS holdout_opens (
        id INTEGER PRIMARY KEY AUTOINCREMENT, opened_at TEXT NOT NULL, trial_id INTEGER NOT NULL, reason TEXT NOT NULL)""")
    return con


def _as_date(x) -> date:
    return x if isinstance(x, date) and not isinstance(x, datetime) else pd.Timestamp(x).date()


def check_slice(start, end, purpose: str = "fit or score") -> None:
    """Raises HoldoutLocked when the slice touches the locked holdout."""
    start, end = _as_date(start), _as_date(end)
    if end < start:
        raise ValueError("the slice ends before it starts")
    if end >= ml.HOLDOUT_START:
        raise HoldoutLocked(f"Cannot {purpose} on {start} to {end}: dates from {ml.HOLDOUT_START} on are the locked holdout.")


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:16]


def cost_version() -> str:
    """Fingerprint of the charges table the run was costed with (historical rates apply by trade date)."""
    p = config.REFERENCE_DIR / "charges.yaml"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else "none"


def log_trial(kind: str, family: str, name: str, spec: dict, start, end, metrics: dict, note: str = "") -> int:
    """Record one trial and return its id. `family` groups variants of one idea (the trial budget is per family and
    overall); `metrics` should carry at least sharpe_daily (mean/std of daily P&L, not annualised) and days."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    check_slice(start, end, "log a trial")
    clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in metrics.items()}
    with _con() as con:
        cur = con.execute(
            'INSERT INTO trials (logged_at, kind, family, name, spec_hash, spec, start, "end", cost_version, metrics, note) '
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), kind, family, name, spec_hash(spec),
             json.dumps(spec, sort_keys=True, default=str), str(_as_date(start)), str(_as_date(end)), cost_version(),
             json.dumps(clean, default=float), note))
        return int(cur.lastrowid)


def trials(kind: str | None = None) -> pd.DataFrame:
    with _con() as con:
        df = pd.read_sql_query("SELECT * FROM trials" + (" WHERE kind = ?" if kind else "") + " ORDER BY id", con,
                               params=[kind] if kind else None)
    df["metrics"] = df["metrics"].map(json.loads)
    return df


def count(family: str | None = None) -> int:
    with _con() as con:
        if family:
            return int(con.execute("SELECT count(*) FROM trials WHERE family = ?", [family]).fetchone()[0])
        return int(con.execute("SELECT count(*) FROM trials").fetchone()[0])


def families() -> dict[str, int]:
    with _con() as con:
        return dict(con.execute("SELECT family, count(*) FROM trials GROUP BY 1 ORDER BY 1").fetchall())


def trial_sharpes() -> np.ndarray:
    """Per-period (daily) Sharpe of every logged trial that reported one: the input robust.deflated_sharpe needs."""
    t = trials()
    vals = [m.get("sharpe_daily") for m in t["metrics"]] if len(t) else []
    return np.array([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
