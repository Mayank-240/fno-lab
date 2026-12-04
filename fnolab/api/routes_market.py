"""Market-wide positioning data."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from fnolab.api.serial import clean
from fnolab.data import participants

router = APIRouter()
KEEP = ["d", "who", "fut_idx_long", "fut_idx_short", "net_fut_idx", "net_fut_idx_chg1", "net_fut_idx_chg5",
        "net_idx_calls", "net_idx_calls_chg1", "net_idx_calls_chg5", "net_idx_puts", "net_idx_puts_chg1", "net_idx_puts_chg5",
        "net_fut_stk", "ls_ratio", "long_share", "long_share_pctile"]


@router.get("/api/participants")
def get_participants(days: int = 504):
    t = participants.table()
    if t.empty:
        raise HTTPException(409, "No participant data yet. Press Refresh data on the Overview screen, or run `uv run fnolab eod`.")
    days = max(20, min(int(days), 3000))
    last_day = t["d"].max()
    today = t[t["d"] == last_day][KEEP]
    wide = t.pivot(index="d", columns="who", values="net_fut_idx").iloc[-days:]
    share = t.pivot(index="d", columns="who", values="long_share").iloc[-days:]
    history = wide.add_prefix("net_").join(share.add_prefix("share_")).reset_index()
    return clean({"as_of": last_day, "from": t["d"].min(), "sessions": int(t["d"].nunique()),
                  "today": today, "history": history, "findings": participants.findings(t), "rules": participants.RULES})
