"""Corporate actions from NSE's daily "PR" zip (the bc*.csv inside it).

It is a whole-market file, so nothing about which stocks you hold or look at leaves
the machine. Each day's file lists actions whose ex-date falls from about two days
back to at least a week ahead, so every third session is fetched (plus the latest
few) rather than all of them.

Parsed: bonus issues and face-value splits (as old shares / new shares) and cash
dividends per share. Rights issues, demergers and mergers are recorded by name but
carry no adjustment factor.
"""
from __future__ import annotations

import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from fnolab import config

BASE = "https://nsearchives.nseindia.com/archives/equities/bhavcopy/pr"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
EQUITY_SERIES = {"EQ", "BE", "BZ"}
EVERY = 1  # every session: older files look only a few days ahead, so sampling missed actions

_BONUS = re.compile(r"\bBON(?:US)?\b\D{0,4}(\d+)\s*:\s*(\d+)")  # "BONUS 1:1", "BONUS- 1:2", "BON 1:1"
# "FV SPLIT RS.10/- TO RS.2/-", "FV SPLT RS10TORE1", "FVS RS.5TORE.1", "FV SPL 10 TO 2", "SPLIT RS10 TO 2"
_SPLIT = re.compile(r"(?:FV\s*SPL(?:I)?T?|FVS|FACE VALUE SPLIT|SUB-?DIVISION|CONSOLIDATION|\bSPLIT)\D*?(?:(?:RS|RE)\.?\s*)?(\d+(?:\.\d+)?)\s*(?:/-)?\s*(?:PER SH(?:ARE)?\s*)?TO\s*(?:(?:RS|RE)\.?\s*)?(\d+(?:\.\d+)?)")
_AMOUNT = re.compile(r"(?:RS|RE)\.?\s*([\d]+(?:\.\d+)?)")


def raw_dir() -> Path:
    return config.EOD_RAW_DIR / "bc"


def store() -> Path:
    return config.EOD_DIR / "actions.parquet"


def parse_purpose(text: str) -> tuple[float, float, str]:
    """(factor, dividend per share, kind). factor = old shares / new shares, 1.0 if none."""
    t = re.sub(r"\s+", " ", str(text).upper()).strip()
    factor, kinds = 1.0, []
    m = _BONUS.search(t)
    if m and int(m.group(1)) > 0 and int(m.group(2)) > 0:
        a, b = int(m.group(1)), int(m.group(2))  # a new shares for every b held
        factor *= b / (a + b)
        kinds.append("bonus")
    rest = t
    m = _SPLIT.search(t)
    if m and float(m.group(1)) > 0 and float(m.group(2)) > 0:
        factor *= float(m.group(2)) / float(m.group(1))
        kinds.append("split" if float(m.group(2)) < float(m.group(1)) else "consolidation")
        rest = t[: m.start()] + t[m.end():]
    dividend = 0.0
    rest = re.sub(r"R(?:I)?GHTS?[^/+]*", " ", rest)  # a rights premium is not a dividend
    rest = rest.replace("SUB-DIVISION", " ").replace("SUBDIVISION", " ")
    if "DIV" in rest:
        dividend = sum(float(x) for x in _AMOUNT.findall(rest))
        if not dividend:  # other spellings: "DIV - 2.4 RS PER SH", "DIV-145/SPLDIV-130"
            dividend = sum(float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:RS|RE)\b", rest)) or \
                sum(float(x) for x in re.findall(r"DIV\s*-\s*(\d+(?:\.\d+)?)", rest))
        kinds.append("dividend")
    for word, kind in (("DEMERG", "demerger"), ("RGHT", "rights"), ("RIGHTS", "rights"), ("MERGER", "merger"), ("AMALGAM", "merger")):
        if word in t and kind not in kinds and not (kind == "merger" and "DEMERG" in t):
            kinds.append(kind)
    return factor, dividend, "+".join(kinds)


def _fetch(d: date, session: requests.Session) -> str:
    out = raw_dir() / str(d.year) / f"{d}.csv"
    if out.exists():
        return "have"
    for attempt in range(3):
        try:
            r = session.get(f"{BASE}/PR{d:%d%m%y}.zip", headers=UA, timeout=40)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 404:
            time.sleep(0.3)
            return "none"
        if r.status_code == 200 and len(r.content) > 1000:
            try:
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    name = next(n for n in z.namelist() if n.lower().startswith("bc") and n.lower().endswith(".csv"))
                    data = z.read(name)
            except (zipfile.BadZipFile, StopIteration):
                return "error"
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".part")
            tmp.write_bytes(data)  # only the corporate-actions csv is kept, not the 500 KB zip
            tmp.rename(out)
            time.sleep(0.3)
            return "new"
        time.sleep(5 * (attempt + 1))
    return "error"


def _sessions() -> list[date]:
    days = sorted(date.fromisoformat(p.stem) for p in (config.EOD_RAW_DIR / "cm").glob("*/*.zip"))
    return days


def download(log=print) -> dict:
    days = _sessions()
    if not days:
        log("actions: no cash-market sessions yet; run the daily download first")
        return {}
    want = sorted(set(days[::EVERY]) | set(days[-4:]))
    none_file = raw_dir() / "no_file.json"
    raw_dir().mkdir(parents=True, exist_ok=True)
    known_none = set(json.loads(none_file.read_text())) if none_file.exists() else set()
    todo = [d for d in want if str(d) not in known_none and not (raw_dir() / str(d.year) / f"{d}.csv").exists()]
    counts = {"new": 0, "none": 0, "error": 0, "have": 0}
    with requests.Session() as s, ThreadPoolExecutor(2) as ex:
        for n, (d, st) in enumerate(zip(todo, ex.map(lambda d: _fetch(d, s), todo))):
            counts[st] += 1
            if st == "none" and (days[-1] - d).days > 5:
                known_none.add(str(d))
            if n and n % 100 == 0:
                log(f"  actions: {n}/{len(todo)} {counts}")
    none_file.write_text(json.dumps(sorted(known_none)))
    log(f"actions: {counts}")
    return counts


def _read(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, dtype=str, skipinitialspace=True, encoding_errors="replace")
    df.columns = [c.strip() for c in df.columns]
    df = df.apply(lambda c: c.str.strip())
    ex = df["EX_DT"]
    # two layouts over the years: 28/10/2024 and 2024-10-28
    d1 = pd.to_datetime(ex, format="%d/%m/%Y", errors="coerce")
    d2 = pd.to_datetime(ex, format="%Y-%m-%d", errors="coerce")
    return pd.DataFrame({"ex_date": d1.fillna(d2), "symbol": df["SYMBOL"], "series": df["SERIES"], "purpose": df["PURPOSE"],
                         "seen": pd.Timestamp(p.stem)})


def build(log=print) -> pd.DataFrame:
    files = sorted(raw_dir().glob("*/*.csv"))
    if not files:
        return pd.DataFrame()
    frames, bad = [], 0
    for f in files:
        try:
            frames.append(_read(f))
        except Exception:
            bad += 1
    df = pd.concat(frames, ignore_index=True)
    df = df[df["series"].isin(EQUITY_SERIES) & df["ex_date"].notna() & df["purpose"].notna()]
    # the latest file to mention an action wins (dates and terms get revised)
    df = df.sort_values("seen").drop_duplicates(["symbol", "ex_date", "purpose"], keep="last")
    parsed = df["purpose"].map(parse_purpose)
    df["factor"] = parsed.map(lambda x: x[0])
    df["dividend"] = parsed.map(lambda x: x[1])
    df["kind"] = parsed.map(lambda x: x[2])
    df = df[df["kind"] != ""]
    # the same action is often re-worded between files ("AGM/DIV - RS 512" then "DIV - RS 512"): count it once
    df = df.drop_duplicates(["symbol", "ex_date", "factor", "dividend", "kind"], keep="last")
    worded = df["kind"].str.contains("dividend") & (df["dividend"] > 0)
    df = df[~(worded & df.duplicated(["symbol", "ex_date", "dividend"], keep="last"))]
    # one row per symbol and ex-date: factors multiply, dividends add
    out = df.groupby(["symbol", "ex_date"], as_index=False).agg(
        factor=("factor", "prod"), dividend=("dividend", "sum"),
        kind=("kind", lambda s: "+".join(sorted(set("+".join(s).split("+"))))),
        purpose=("purpose", lambda s: " / ".join(sorted(set(s)))))
    meta = {"first_file": files[0].stem, "last_file": files[-1].stem, "files": len(files), "unreadable": bad}
    store().parent.mkdir(parents=True, exist_ok=True)
    out.sort_values(["symbol", "ex_date"]).to_parquet(store(), index=False)
    (config.EOD_DIR / "actions_meta.json").write_text(json.dumps(meta))
    log(f"actions: {len(out):,} records from {len(files)} files ({files[0].stem} to {files[-1].stem})"
        + (f"; {bad} unreadable" if bad else ""))
    return out


def ingest(log=print) -> None:
    download(log)
    build(log)
