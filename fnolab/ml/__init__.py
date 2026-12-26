"""Strategy-model scaffolding: turns backtested option templates into day-by-day evidence about when each one
has paid, without letting the search fool itself.

    quality.py   which sessions' minute data can be trusted for labels (nearest expiry present, contracts covered)
    registry.py  every run that is ever scored is logged here; the count feeds the deflated Sharpe ratio.
                 Also the holdout lock: nothing in this package may fit or score on dates from HOLDOUT_START on.
    features.py  one row per session of inputs known strictly before the entry time
    labels.py    fixed strategy templates run once each over the development slice; per-day net P&L
    models.py    Log-HAR volatility forecast, regularised logistic take/skip model, purged validation
    suggest.py   the ranked list shown to the user: template, take or skip, and the evidence behind it

Scope of this first version: NIFTY only, entries at 09:20, development slice 2018-01-01 to 2025-12-31.
"""
from __future__ import annotations

from datetime import date

from fnolab import config

UNDERLYING = "NIFTY"
ENTRY_TIME = "09:20"
DEV_START = date(2018, 1, 1)
DEV_END = date(2025, 12, 31)
HOLDOUT_START = date(2026, 1, 1)
HOLDOUT_END = date(2026, 12, 27)   # the locked final-check slice ends here; the paper forward test owns every later session   # locked: see registry.check_slice
ML_DIR = config.DATA_DIR / "ml"
