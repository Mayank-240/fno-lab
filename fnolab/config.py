"""Paths and settings. Override with environment variables or config.yaml in the project root."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
_cfg_file = ROOT / "config.yaml"
_cfg = yaml.safe_load(_cfg_file.read_text()) if _cfg_file.exists() else {}


def _get(key: str, default: str) -> Path:
    return Path(os.environ.get(f"FNOLAB_{key.upper()}", _cfg.get(key, default))).expanduser()


# The minute archive kept by marketdata_service. Never written to by this project.
ARCHIVE_DIR = _get("archive_dir", "~/Desktop/market data")
DATA_DIR = _get("data_dir", str(ROOT / "data"))
RUNS_DIR = _get("runs_dir", str(ROOT / "runs"))
FORWARD_DIR = _get("forward_dir", str(ROOT / "forward"))  # forward tests: strategies being tracked after a commit date
STRATEGY_DIR = ROOT / "strategies"
REFERENCE_DIR = ROOT / "fnolab" / "reference"

MINUTE_DIR = DATA_DIR / "minute"  # per-day cache built from the archive
EOD_RAW_DIR = DATA_DIR / "eod_raw"  # downloaded NSE files, kept as-is
EOD_DIR = DATA_DIR / "eod"  # parsed parquet

# Underlyings with minute data that the backtester supports.
#   strike_step     nominal gap between strikes (used for "N strikes from ATM")
#   reference       "future": there is no spot series, so the cache step synthesises one
#                   from the futures contract that the nearest option expiry settles into
#   strike_ladder   count "N strikes from ATM" along the strikes actually listed that day,
#                   because the exchange has changed the strike gap over time
# MCX steps are the gaps seen near the money in the archive on 2026-10-20.
UNDERLYINGS = {
    "NIFTY": {"exchange": "NSE", "strike_step": 50},
    "BANKNIFTY": {"exchange": "NSE", "strike_step": 100},
    "SENSEX": {"exchange": "BSE", "strike_step": 100},
    "CRUDEOIL": {"exchange": "MCX", "strike_step": 50, "reference": "future", "strike_ladder": True},
    "NATURALGAS": {"exchange": "MCX", "strike_step": 5, "reference": "future", "strike_ladder": True},
    "GOLD": {"exchange": "MCX", "strike_step": 500, "reference": "future", "strike_ladder": True},
    "GOLD_MINI": {"exchange": "MCX", "strike_step": 500, "reference": "future", "strike_ladder": True},
    "SILVER": {"exchange": "MCX", "strike_step": 1000, "reference": "future", "strike_ladder": True},
    "SILVER_MINI": {"exchange": "MCX", "strike_step": 1000, "reference": "future", "strike_ladder": True},
}
