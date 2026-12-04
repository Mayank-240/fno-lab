"""Participant-wise open interest in NSE equity derivatives (Client / DII / FII / Pro).

NSE Clearing publishes one small whole-market CSV per session (number of contracts,
long and short, by instrument group). Nothing about what you hold or look at is sent.
This is positioning data. No signal built on it has been tested in this project.
"""
from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from fnolab import config
from fnolab.data.eod import UA

BASE = "https://nsearchives.nseindia.com/content/nsccl"
SINCE = date(2018, 1, 1)
WHO = ["Client", "DII", "FII", "Pro"]
COLS = {
    "Future Index Long": "fut_idx_long", "Future Index Short": "fut_idx_short",
    "Future Stock Long": "fut_stk_long", "Future Stock Short": "fut_stk_short",
    "Option Index Call Long": "opt_idx_call_long", "Option Index Put Long": "opt_idx_put_long",
    "Option Index Call Short": "opt_idx_call_short", "Option Index Put Short": "opt_idx_put_short",
    "Option Stock Call Long": "opt_stk_call_long", "Option Stock Put Long": "opt_stk_put_long",
    "Option Stock Call Short": "opt_stk_call_short", "Option Stock Put Short": "opt_stk_put_short",
}
RULES = {"extreme_pct": 90.0, "low_pct": 10.0, "big_move_pct_of_range": 25.0}


def raw_dir() -> Path:
    return config.EOD_RAW_DIR / "participants"


def table_file() -> Path:
    return config.EOD_DIR / "participants.parquet"


def _raw(d: date) -> Path:
    return raw_dir() / str(d.year) / f"{d}.csv"


def parse(text: str, d: date) -> pd.DataFrame:
    """One file -> one row per participant. The first line is a title; column names carry stray spaces."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.lstrip('"').startswith("Client Type"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = [str(c).strip() for c in df.columns]
    df["Client Type"] = df["Client Type"].astype(str).str.strip()
    df = df[df["Client Type"].isin(WHO)]
    out = pd.DataFrame({"d": pd.Timestamp(d), "who": df["Client Type"].values})
    for src, dst in COLS.items():
        out[dst] = pd.to_numeric(df[src], errors="coerce").values
    return out


def _fetch(d: date, session: requests.Session) -> tuple[date, str]:
    p = _raw(d)
    if p.exists():
        return d, "have"
    for attempt in range(3):
        try:
            r = session.get(f"{BASE}/fao_participant_oi_{d:%d%m%Y}.csv", headers=UA, timeout=30)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 404:
            time.sleep(0.3)
            return d, "none"
        if r.status_code == 200 and b"Client Type" in r.content[:400]:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.rename(p)
            time.sleep(0.3)
            return d, "new"
        time.sleep(5 * (attempt + 1))  # throttled or a transient error: back off
    return d, "error"


def ingest(log=print, sessions: list[date] | None = None) -> dict:
    """Download files for sessions not yet held, then rebuild the table."""
    if sessions is None:
        from fnolab.data.span import all_sessions

        sessions = all_sessions()
    raw_dir().mkdir(parents=True, exist_ok=True)
    nf = raw_dir() / "no_file.json"
    none = set(json.loads(nf.read_text())) if nf.exists() else set()
    latest = sessions[-1] if sessions else date.today()
    todo = [d for d in sessions if d >= SINCE and str(d) not in none and not _raw(d).exists()]
    counts = {"new": 0, "none": 0, "error": 0, "have": 0}
    with requests.Session() as s, ThreadPoolExecutor(2) as ex:
        for d, st in ex.map(lambda d: _fetch(d, s), todo):
            counts[st] += 1
            if st == "none" and (latest - d).days > 5:  # a recent gap may just be "not published yet"
                none.add(str(d))
    nf.write_text(json.dumps(sorted(none)))
    files = sorted(raw_dir().glob("*/*.csv"))
    frames, bad = [], 0
    for f in files:
        try:
            frames.append(parse(f.read_text(errors="replace"), date.fromisoformat(f.stem)))
        except Exception:
            bad += 1
    if frames:
        pd.concat(frames, ignore_index=True).sort_values(["d", "who"]).to_parquet(table_file(), index=False)
    table.cache_clear()
    log(f"participants: {counts}; {len(frames)} sessions held" + (f"; {bad} unreadable" if bad else ""))
    return counts


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """Per session and participant: net positions, their changes, and the index-futures long/short ratio."""
    if not table_file().exists():
        return pd.DataFrame()
    df = pd.read_parquet(table_file()).sort_values(["who", "d"]).reset_index(drop=True)
    df["net_fut_idx"] = df["fut_idx_long"] - df["fut_idx_short"]
    df["net_idx_calls"] = df["opt_idx_call_long"] - df["opt_idx_call_short"]
    df["net_idx_puts"] = df["opt_idx_put_long"] - df["opt_idx_put_short"]
    df["net_fut_stk"] = df["fut_stk_long"] - df["fut_stk_short"]
    g = df.groupby("who")
    for col in ("net_fut_idx", "net_idx_calls", "net_idx_puts"):
        df[f"{col}_chg1"] = g[col].diff(1)
        df[f"{col}_chg5"] = g[col].diff(5)
    df["ls_ratio"] = df["fut_idx_long"] / df["fut_idx_short"].replace(0, np.nan)
    df["long_share"] = df["fut_idx_long"] / (df["fut_idx_long"] + df["fut_idx_short"]).replace(0, np.nan) * 100
    # where today's long share sits among this participant's own previous 252 sessions
    df["long_share_pctile"] = g["long_share"].transform(
        lambda s: s.rolling(252, min_periods=60).apply(lambda w: (w[:-1] < w[-1]).mean() * 100, raw=True))
    return df


def findings(t: pd.DataFrame) -> list[dict]:
    """Rule-based remarks on the latest session. Positioning only: nothing here is a tested signal."""
    if t.empty:
        return []
    last = t[t["d"] == t["d"].max()].set_index("who")
    out = []
    names = {"FII": "Foreign investors (FII)", "Client": "Clients (retail and others)", "Pro": "Proprietary desks", "DII": "Domestic institutions (DII)"}
    for who in ("FII", "Client", "Pro"):
        if who not in last.index:
            continue
        r = last.loc[who]
        p = r["long_share_pctile"]
        if not np.isfinite(p):
            continue
        desc = f"{names[who]} hold {r['long_share']:.0f}% of their index-futures contracts long (ratio {r['ls_ratio']:.2f})"
        rule = f"watch when the long share is above the {RULES['extreme_pct']:.0f}th or below the {RULES['low_pct']:.0f}th percentile of its own past year"
        if p >= RULES["extreme_pct"]:
            out.append({"level": "watch", "headline": f"{desc}: more long than on {p:.0f}% of their own days in the past year", "rule": rule})
        elif p <= RULES["low_pct"]:
            out.append({"level": "watch", "headline": f"{desc}: more short than on {100 - p:.0f}% of their own days in the past year", "rule": rule})
        else:
            out.append({"level": "info", "headline": f"{desc}: {p:.0f}th percentile of the past year", "rule": rule})
    for who in ("FII", "Client"):
        if who not in last.index:
            continue
        h = t[t["who"] == who].iloc[-252:]
        rng = h["net_fut_idx"].max() - h["net_fut_idx"].min()
        chg = last.loc[who, "net_fut_idx_chg5"]
        if np.isfinite(chg) and rng > 0 and abs(chg) >= RULES["big_move_pct_of_range"] / 100 * rng:
            out.append({"level": "watch", "headline": f"{names[who]} moved their net index-futures position by {chg:+,.0f} contracts in five sessions",
                        "rule": f"watch when the five-session change exceeds {RULES['big_move_pct_of_range']:.0f}% of the past year's range ({rng:,.0f} contracts)"})
    out.append({"level": "info", "headline": "These are positions, not a tested signal: no strategy here has been checked against them",
                "rule": "contracts are counted without regard to size or expiry, and index contract sizes changed in 2024 and 2025, so long histories are not like for like"})
    order = {"risk": 0, "watch": 1, "good": 2, "info": 3}
    return sorted(out, key=lambda x: order[x["level"]])
