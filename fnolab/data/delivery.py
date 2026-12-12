"""Delivery data: how many of the shares traded in a stock on a day were actually delivered.

Source: NSE's whole-market "full bhavcopy with delivery" file, one CSV per session at
  https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_DDMMYYYY.csv
(columns SYMBOL, SERIES, DATE1, ..., TTL_TRD_QNTY, ..., DELIV_QTY, DELIV_PER; comma-plus-space
separated). Checked 2026-12-06: present from 2019-09-30; sampled days before that return 404.
Only the whole-market file is downloaded, so nothing about which stocks you look at leaves the machine.

Only series EQ and BE are kept. The exchange prints "-" for delivery on some rows (most BE rows,
whose trades are all settled by delivery); those rows are dropped, not counted as zero, so a day
on which a stock traded only in BE has no delivery value.

On a few days the archive serves the wrong thing under that name (2021-11-04, the Diwali special session:
the previous day's file; 2022-08-08: a spreadsheet). For those, and only those, the older per-day file
  https://nsearchives.nseindia.com/archives/equities/mto/MTO_DDMMYYYY.DAT
(same whole-market delivery figures, no BE rows) is fetched instead.

Raw files are kept gzip-compressed (content unchanged) under data/eod_raw/delivery/<year>/
(<date>.csv.gz for the full bhavcopy, <date>.dat.gz for an MTO file).
"""
from __future__ import annotations

import gzip
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
from pathlib import Path

import duckdb
import pandas as pd
import requests

from fnolab import config
from fnolab.data.eod import UA

BASE = "https://nsearchives.nseindia.com/products/content"
SINCE = date(2012, 3, 1)
FULL_START = date(2019, 10, 1)  # the full bhavcopy exists from about here; earlier days come from the MTO file
SERIES = ("EQ", "BE")
COLUMNS = ["d", "symbol", "series", "traded_qty", "deliv_qty", "deliv_pct"]


def raw_dir() -> Path:
    return config.EOD_RAW_DIR / "delivery"


def out_dir() -> Path:
    return config.EOD_DIR / "delivery"


def _raw(d: date) -> Path:
    return raw_dir() / str(d.year) / f"{d}.csv.gz"


def url(d: date) -> str:
    return f"{BASE}/sec_bhavdata_full_{d:%d%m%Y}.csv"


def sessions() -> list[date]:
    """Trading days = the dates present in the cash-market parquet (no holiday guessing)."""
    files = list((config.EOD_DIR / "cm").glob("*.parquet"))
    if not files:
        return []
    rows = duckdb.connect().execute(
        f"SELECT DISTINCT d FROM read_parquet('{config.EOD_DIR}/cm/*.parquet') ORDER BY d").fetchall()
    return [pd.Timestamp(r[0]).date() for r in rows]


def parse(text: str, d: date) -> pd.DataFrame:
    """One file -> rows (d, symbol, series, traded_qty, deliv_qty, deliv_pct) for EQ and BE with a delivery figure."""
    df = pd.read_csv(io.StringIO(text), skipinitialspace=True, dtype=str)
    df.columns = [str(c).strip() for c in df.columns]
    for c in ("SYMBOL", "SERIES", "DATE1"):
        df[c] = df[c].astype(str).str.strip()
    dates = pd.to_datetime(df["DATE1"], format="%d-%b-%Y", errors="coerce").dropna().unique()
    if len(dates) != 1 or pd.Timestamp(dates[0]).date() != d:
        raise ValueError(f"file is dated {[str(pd.Timestamp(x).date()) for x in dates]}, expected {d}")
    df = df[df["SERIES"].isin(SERIES)]
    out = pd.DataFrame({
        "d": pd.Timestamp(d), "symbol": df["SYMBOL"].values, "series": df["SERIES"].values,
        "traded_qty": pd.to_numeric(df["TTL_TRD_QNTY"].str.strip(), errors="coerce").values,
        "deliv_qty": pd.to_numeric(df["DELIV_QTY"].str.strip(), errors="coerce").values,
        "deliv_pct": pd.to_numeric(df["DELIV_PER"].str.strip(), errors="coerce").values,
    })
    out = out.dropna(subset=["traded_qty", "deliv_qty", "deliv_pct"])  # "-" means not reported: drop, never zero
    return out.astype({"traded_qty": "int64", "deliv_qty": "int64", "deliv_pct": "float64"}).reset_index(drop=True)


def parse_mto(text: str, d: date) -> pd.DataFrame:
    """The older per-day delivery file (MTO_DDMMYYYY.DAT), same output as `parse`. Used only for the few days
    whose full bhavcopy is wrong on the archive. It has no BE rows (no delivery figure is given for BE)."""
    lines = text.splitlines()
    m = next((ln for ln in lines[:5] if "rade Date <" in ln), "")  # a few files drop the first letter
    stamp = m.split("rade Date <", 1)[-1][:11]
    if pd.to_datetime(stamp, format="%d-%b-%Y", errors="coerce") != pd.Timestamp(d):
        raise ValueError(f"MTO file header {m!r} does not match {d}")
    rows = [ln.split(",") for ln in lines if ln.startswith("20,")]
    df = pd.DataFrame([r[2:7] for r in rows if len(r) >= 7], columns=["symbol", "series", "t", "q", "p"])
    df = df[df["series"].str.strip().isin(SERIES)]
    out = pd.DataFrame({
        "d": pd.Timestamp(d), "symbol": df["symbol"].str.strip().values, "series": df["series"].str.strip().values,
        "traded_qty": pd.to_numeric(df["t"].str.strip(), errors="coerce").values,
        "deliv_qty": pd.to_numeric(df["q"].str.strip(), errors="coerce").values,
        "deliv_pct": pd.to_numeric(df["p"].str.strip(), errors="coerce").values,
    }).dropna(subset=["traded_qty", "deliv_qty", "deliv_pct"])
    return out.astype({"traded_qty": "int64", "deliv_qty": "int64", "deliv_pct": "float64"}).reset_index(drop=True)


def mto_url(d: date) -> str:
    return f"https://nsearchives.nseindia.com/archives/equities/mto/MTO_{d:%d%m%Y}.DAT"


def _mto_raw(d: date) -> Path:
    return raw_dir() / str(d.year) / f"{d}.dat.gz"


def _looks_right(content: bytes) -> bool:
    head = content[:400]
    return b"SYMBOL" in head and b"DELIV_QTY" in head


def _right_day(content: bytes, d: date, parser) -> bool:
    try:
        return len(parser(content.decode("utf-8", errors="replace"), d)) > 0
    except Exception:
        return False


def _save(p: Path, content: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_bytes(gzip.compress(content))
    tmp.rename(p)


def _fetch_mto(d: date, session: requests.Session) -> str:
    """One try at the older MTO file: "new", "none" (the archive has no file for the day) or "error"."""
    try:
        m = session.get(mto_url(d), headers=UA, timeout=30)
    except requests.RequestException:
        return "error"
    time.sleep(0.3)
    if m.status_code == 404:
        return "none"
    if m.status_code == 200 and _right_day(m.content, d, parse_mto):
        _save(_mto_raw(d), m.content)
        return "new"
    return "error"


def _fetch(d: date, session: requests.Session) -> tuple[date, str]:
    if _raw(d).exists() or _mto_raw(d).exists():
        return d, "have"
    for attempt in range(3):
        if d < FULL_START:  # before the full bhavcopy existed: the MTO file is the only source
            st = _fetch_mto(d, session)
            if st != "error":
                return d, st
            time.sleep(5 * (attempt + 1))
            continue
        try:
            r = session.get(url(d), headers=UA, timeout=30)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 404:
            time.sleep(0.3)
            st = _fetch_mto(d, session)  # the full file is missing for the odd day; the MTO file may still exist
            if st != "error":
                return d, st
        elif r.status_code == 200 and _looks_right(r.content) and _right_day(r.content, d, parse):
            _save(_raw(d), r.content)
            time.sleep(0.3)
            return d, "new"
        elif r.status_code == 200 and len(r.content) > 500:
            # the archive answered with something else (another day's file, a spreadsheet): try the MTO file once
            time.sleep(0.3)
            if _fetch_mto(d, session) == "new":
                return d, "new"
        time.sleep(5 * (attempt + 1))  # throttled, a block page or a transient error: back off and retry
    return d, "error"


def compact(log=print) -> None:
    """Rebuild data/eod/delivery/<year>.parquet for any year whose raw files changed."""
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    for ydir in sorted(p for p in raw_dir().glob("*") if p.is_dir()):
        files = sorted([*ydir.glob("*.csv.gz"), *ydir.glob("*.dat.gz")])
        target = out / f"{ydir.name}.parquet"
        if not files or (target.exists() and target.stat().st_mtime >= max(f.stat().st_mtime for f in files)):
            continue
        frames, bad = [], []
        for f in files:
            parser = parse_mto if f.name.endswith(".dat.gz") else parse
            try:
                frames.append(parser(gzip.decompress(f.read_bytes()).decode("utf-8", errors="replace"),
                                     date.fromisoformat(f.name[:10])))
            except Exception as e:  # a corrupt download should not sink the year
                bad.append(f"{f.name}: {e}")
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True).sort_values(["symbol", "d", "series"])
        df.to_parquet(target, index=False, compression="zstd")
        log(f"delivery {ydir.name}: {len(frames)} days, {len(df):,} rows" + (f"; UNREADABLE: {bad}" if bad else ""))


def ingest(start: date | str | None = None, log=print, days: list[date] | None = None) -> dict:
    """Download every missing trading day from `start` (default 2012-03-01) to the latest cash-market day, then compact.

    Resumable: files already held are skipped; days that 404 (and are more than 5 days old) are remembered in
    no_file.json and not asked for again. Errors are not remembered, so they are retried next time.
    """
    start_d = date.fromisoformat(start) if isinstance(start, str) else (start or SINCE)
    days = sessions() if days is None else sorted(days)
    raw_dir().mkdir(parents=True, exist_ok=True)
    nf = raw_dir() / "no_file.json"
    none = set(json.loads(nf.read_text())) if nf.exists() else set()
    latest = days[-1] if days else date.today()
    todo = [d for d in days if d >= start_d and str(d) not in none and not _raw(d).exists() and not _mto_raw(d).exists()]
    counts = {"new": 0, "none": 0, "error": 0, "have": 0}
    errors = []
    with requests.Session() as s, ThreadPoolExecutor(2) as ex:
        for n, (d, st) in enumerate(ex.map(lambda d: _fetch(d, s), todo)):
            counts[st] += 1
            if st == "none" and (latest - d).days > 5:  # a recent gap may just be "not published yet"
                none.add(str(d))
            if st == "error":
                errors.append(str(d))
            if n and n % 200 == 0:
                log(f"  delivery: {n}/{len(todo)} {counts}")
                nf.write_text(json.dumps(sorted(none)))
    nf.write_text(json.dumps(sorted(none)))
    compact(log)
    history.cache_clear()
    log(f"delivery: {counts}" + (f" errors on {errors[:10]}" if errors else ""))
    return {**counts, "error_days": errors}


def _table() -> str | None:
    return f"read_parquet('{out_dir()}/*.parquet')" if any(out_dir().glob("*.parquet")) else None


@lru_cache(maxsize=256)
def history(symbol: str) -> pd.DataFrame:
    """One row per session with delivery data: d, deliv_qty (raw shares, EQ+BE summed), deliv_pct (0-100,
    recomputed from the summed quantities). Days without data are absent. Treat as read-only: it is cached."""
    t = _table()
    if t is None:
        return pd.DataFrame({"d": pd.Series(dtype="datetime64[ns]"), "deliv_qty": pd.Series(dtype=float),
                             "deliv_pct": pd.Series(dtype=float)})
    df = duckdb.connect().execute(
        f"""SELECT d, sum(deliv_qty)::DOUBLE deliv_qty, sum(traded_qty)::DOUBLE traded_qty
            FROM {t} WHERE symbol = ? GROUP BY d ORDER BY d""", [symbol]).df()
    df["d"] = pd.to_datetime(df["d"]).astype("datetime64[ns]")
    df["deliv_pct"] = (df["deliv_qty"] / df["traded_qty"].where(df["traded_qty"] > 0)) * 100
    df = df.dropna(subset=["deliv_pct"])
    return df[["d", "deliv_qty", "deliv_pct"]].reset_index(drop=True)


def coverage() -> dict:
    """First and last day held, days held, and trading days (cash-market calendar, from SINCE) with no data."""
    t = _table()
    cal = [d for d in sessions() if d >= SINCE]
    held = []
    if t is not None:
        held = [pd.Timestamp(r[0]).date() for r in duckdb.connect().execute(f"SELECT DISTINCT d FROM {t} ORDER BY d").fetchall()]
    hs = set(held)
    missing = [d for d in cal if d not in hs]
    return {"first": str(held[0]) if held else None, "last": str(held[-1]) if held else None, "days": len(held),
            "calendar_days": len(cal), "missing": len(missing), "missing_days": [str(d) for d in missing]}
