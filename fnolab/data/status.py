"""What data is on disk, how fresh it is, and where the holes are."""
from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

from fnolab import config
from fnolab.data import minute


def minute_coverage() -> pd.DataFrame:
    rows = []
    for name in config.UNDERLYINGS:
        for kind in ("OPTION", "FUTURE"):
            d = config.MINUTE_DIR / f"{name}_{kind}"
            days = sorted(p.name[2:] for p in d.glob("d=*")) if d.exists() else []
            rows.append({"Dataset": f"{name} {kind.lower()}s (1-minute)", "From": days[0] if days else None,
                         "To": days[-1] if days else None, "Sessions": len(days)})
        sp = config.MINUTE_DIR / f"{name}_SPOT.parquet"
        if sp.exists():
            a, b, n = duckdb.connect().execute(
                f"SELECT min(ts)::DATE, max(ts)::DATE, count(DISTINCT ts::DATE) FROM '{sp}'").fetchone()
            rows.append({"Dataset": f"{name} spot (1-minute)", "From": str(a), "To": str(b), "Sessions": n})
    return pd.DataFrame(rows)


def eod_coverage() -> pd.DataFrame:
    rows = []
    labels = {"cm": "NSE stocks (daily)", "idx": "NSE indices and India VIX (daily)", "fo": "NSE futures and options (daily)"}
    for kind, label in labels.items():
        if not any((config.EOD_DIR / kind).glob("*.parquet")):
            rows.append({"Dataset": label, "From": None, "To": None, "Sessions": 0})
            continue
        a, b, n = duckdb.connect().execute(
            f"SELECT min(d)::DATE, max(d)::DATE, count(DISTINCT d) FROM read_parquet('{config.EOD_DIR}/{kind}/*.parquet')").fetchone()
        rows.append({"Dataset": label, "From": str(a), "To": str(b), "Sessions": n})
    return pd.DataFrame(rows)


def nse_sessions() -> list[date]:
    if not any((config.EOD_DIR / "idx").glob("*.parquet")):
        return []
    rows = duckdb.connect().execute(
        f"SELECT DISTINCT d::DATE FROM read_parquet('{config.EOD_DIR}/idx/*.parquet') ORDER BY 1").fetchall()
    return [r[0] for r in rows]


def minute_gaps(name: str = "NIFTY") -> list[date]:
    """NSE sessions (per the index file) inside the archive's range that have no minute option data."""
    d = config.MINUTE_DIR / f"{name}_OPTION"
    have = {date.fromisoformat(p.name[2:]) for p in d.glob("d=*")} if d.exists() else set()
    if not have:
        return []
    lo, hi = min(have), max(have)
    return [s for s in nse_sessions() if lo <= s <= hi and s not in have]


def archive_lag_sessions(name: str = "NIFTY") -> tuple[date | None, int]:
    """Last day in the minute archive and how many NSE sessions have passed since."""
    days = minute.trading_days(name) if (config.MINUTE_DIR / f"{name}_SPOT.parquet").exists() else []
    if not days:
        return None, 0
    return days[-1], sum(1 for s in nse_sessions() if s > days[-1])


def status_text() -> str:
    last, lag = archive_lag_sessions()
    out = [minute_coverage().to_string(index=False), "", eod_coverage().to_string(index=False), ""]
    if lag:
        out.append(f"Minute archive ends {last}: {lag} NSE sessions behind.")
    gaps = minute_gaps()
    out.append(f"NIFTY option sessions missing inside the archive range (checked from March 2012): {len(gaps)}")
    return "\n".join(out)
