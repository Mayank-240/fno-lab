"""One-click data refresh: rebuild the minute cache from the archive, then download
new NSE daily files. Nothing else: it never runs or touches marketdata_service, so it
cannot fetch new minute data - it only picks up what that service has already stored.
"""
from __future__ import annotations

import os
from pathlib import Path

from fnolab import config


class Busy(RuntimeError):
    """Another refresh is already running."""


def lock_path() -> Path:
    return config.DATA_DIR / "refresh.lock"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_locked() -> bool:
    p = lock_path()
    try:
        return _alive(int(p.read_text().strip()))
    except (FileNotFoundError, ValueError):
        return False


def _acquire() -> None:
    p = lock_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if is_locked():
                raise Busy("A data refresh is already running.")
            p.unlink(missing_ok=True)  # left behind by a run that died
            continue
        with os.fdopen(fd, "w") as f:
            f.write(str(os.getpid()))
        return
    raise Busy("A data refresh is already running.")


def run(log=print, progress=None) -> dict:
    """Run the two steps under a lock. Raises Busy if a refresh is in flight."""
    from fnolab.data import eod, minute, status

    step = progress or (lambda f: None)
    _acquire()
    try:
        step(0.02)
        log("Step 1 of 2: rebuilding the minute cache from the archive")
        minute.build_cache(log=log)
        step(0.4)
        log("Step 2 of 2: downloading new NSE daily files")
        eod.ingest(log=log)
        step(0.9)
        try:  # optional: precomputed research tables, if that module is installed
            from fnolab.analysis import screener

            if hasattr(screener, "build"):
                log("Updating the screener table")
                screener.build(log=log)
        except ImportError:
            pass
        try:  # strategy model inputs (day-quality mask, feature table); no backtests or model fits happen here
            if (config.DATA_DIR / "ml" / "features_NIFTY.parquet").exists():
                from fnolab.ml import cli as ml_cli

                log("Updating the strategy model's inputs")
                ml_cli.refresh_inputs(log=lambda m: None)
                from fnolab.ml import paper

                if (config.DATA_DIR / "ml" / "holds_results.json").exists():
                    paper.update(log=lambda m: None)   # forward sessions only; fits nothing, logs no trial
                    from fnolab.ml import calibrate

                    calibrate.build(log=lambda m: None)   # re-reads a stored result with recorded spreads, once there are any
        except Exception as e:  # never let this stop a data refresh
            log(f"Strategy model inputs not updated: {e}")
        last, lag = status.archive_lag_sessions()
        if last is not None:
            log(f"Minute archive ends {last:%d %b %Y}" + (f": {lag} NSE sessions behind. Run marketdata_service to catch up." if lag else ": up to date."))
        step(1.0)
        log("Done")
        return {"archive_last_day": last, "archive_lag_sessions": lag}
    finally:
        lock_path().unlink(missing_ok=True)
