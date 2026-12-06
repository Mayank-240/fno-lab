"""NSE end-of-day data: cash-market bhavcopy, F&O bhavcopy, index closes, Nifty 500 sector list,
plus corporate actions (fnolab/data/actions.py) and SENSEX lot sizes (fnolab/data/bse.py).

Only whole-market files are downloaded, so nothing about which symbols you hold or
look at ever leaves the machine. Raw files are kept unchanged under data/eod_raw.
"""
from __future__ import annotations

import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from fnolab import config

BASE = "https://nsearchives.nseindia.com"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
UDIFF_START = date(2024, 1, 1)  # new-format files exist from here; older days use the legacy format
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def _url(kind: str, d: date) -> str:
    if kind == "cm":
        if d >= UDIFF_START:
            return f"{BASE}/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
        return f"{BASE}/content/historical/EQUITIES/{d.year}/{MON[d.month-1]}/cm{d:%d}{MON[d.month-1]}{d.year}bhav.csv.zip"
    if kind == "fo":
        return f"{BASE}/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    if kind == "idx":
        return f"{BASE}/content/indices/ind_close_all_{d:%d%m%Y}.csv"
    raise ValueError(kind)


def _raw_path(kind: str, d: date) -> Path:
    ext = "csv" if kind == "idx" else "zip"
    return config.EOD_RAW_DIR / kind / str(d.year) / f"{d}.{ext}"


def _missing_file(kind: str) -> Path:
    return config.EOD_RAW_DIR / kind / "no_file.json"


def _fetch(kind: str, d: date, session: requests.Session) -> tuple[date, str]:
    p = _raw_path(kind, d)
    if p.exists():
        return d, "have"
    for attempt in range(3):
        try:
            r = session.get(_url(kind, d), headers=UA, timeout=30)
        except requests.RequestException:
            time.sleep(1 + attempt)
            continue
        if r.status_code == 404:
            time.sleep(0.3)
            return d, "none"
        if r.status_code == 200 and len(r.content) > 500:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.rename(p)
            time.sleep(0.3)
            return d, "new"
        time.sleep(5 * (attempt + 1))  # throttled or a transient error: back off
    return d, "error"


def download(kind: str, since: date, until: date | None = None, log=print) -> dict:
    until = until or date.today()
    mf = _missing_file(kind)
    mf.parent.mkdir(parents=True, exist_ok=True)
    known_none = set(json.loads(mf.read_text())) if mf.exists() else set()
    days = [since + timedelta(n) for n in range((until - since).days + 1)]
    days = [d for d in days if str(d) not in known_none and not _raw_path(kind, d).exists()]
    counts = {"new": 0, "none": 0, "error": 0, "have": 0}
    errors = []
    with requests.Session() as s, ThreadPoolExecutor(2) as ex:
        for n, (d, st) in enumerate(ex.map(lambda d: _fetch(kind, d, s), days)):
            counts[st] += 1
            if st == "none" and (until - d).days > 5:  # recent 404s may just be "not published yet"
                known_none.add(str(d))
            if st == "error":
                errors.append(str(d))
            if n and n % 200 == 0:
                log(f"  {kind}: {n}/{len(days)} {counts}")
                mf.write_text(json.dumps(sorted(known_none)))
    mf.write_text(json.dumps(sorted(known_none)))
    log(f"{kind}: {counts}" + (f" errors on {errors[:10]}" if errors else ""))
    return {**counts, "error_days": errors}


# ---------------------------------------------------------------- parsing


def _read_zip_csv(p: Path) -> pd.DataFrame:
    with zipfile.ZipFile(p) as z:
        return pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), low_memory=False)


def _parse_cm(p: Path, d: date) -> pd.DataFrame:
    df = _read_zip_csv(p)
    if "TckrSymb" in df.columns:
        out = pd.DataFrame({
            "symbol": df["TckrSymb"], "series": df["SctySrs"], "o": df["OpnPric"], "h": df["HghPric"],
            "l": df["LwPric"], "c": df["ClsPric"], "prev_close": df["PrvsClsgPric"],
            "volume": df["TtlTradgVol"], "turnover": df["TtlTrfVal"], "isin": df["ISIN"],
        })
    else:
        out = pd.DataFrame({
            "symbol": df["SYMBOL"], "series": df["SERIES"], "o": df["OPEN"], "h": df["HIGH"],
            "l": df["LOW"], "c": df["CLOSE"], "prev_close": df["PREVCLOSE"],
            "volume": df["TOTTRDQTY"], "turnover": df["TOTTRDVAL"], "isin": df["ISIN"],
        })
    out = out[out["series"].isin(["EQ", "BE", "BZ"])].copy()
    out.insert(0, "d", pd.Timestamp(d))
    return out


def _parse_fo(p: Path, d: date) -> pd.DataFrame:
    df = _read_zip_csv(p)
    out = pd.DataFrame({
        "d": pd.Timestamp(d), "kind": df["FinInstrmTp"], "symbol": df["TckrSymb"],
        "expiry": pd.to_datetime(df["XpryDt"]), "strike": df["StrkPric"], "cp": df["OptnTp"],
        "o": df["OpnPric"], "h": df["HghPric"], "l": df["LwPric"], "c": df["ClsPric"],
        "settle": df["SttlmPric"], "underlying": df["UndrlygPric"], "oi": df["OpnIntrst"],
        "chg_oi": df["ChngInOpnIntrst"], "volume": df["TtlTradgVol"], "turnover": df["TtlTrfVal"],
        "lot": df["NewBrdLotQty"],
    })
    return out


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _parse_idx(p: Path, d: date) -> pd.DataFrame:
    df = pd.read_csv(p)
    return pd.DataFrame({
        "d": pd.Timestamp(d), "index": df["Index Name"].str.strip(),
        "o": _num(df["Open Index Value"]), "h": _num(df["High Index Value"]),
        "l": _num(df["Low Index Value"]), "c": _num(df["Closing Index Value"]),
        "pe": _num(df["P/E"]), "pb": _num(df["P/B"]), "dy": _num(df["Div Yield"]),
    })


_PARSERS = {"cm": _parse_cm, "fo": _parse_fo, "idx": _parse_idx}
_SORT = {"cm": ["symbol", "d"], "fo": ["symbol", "d", "expiry", "cp", "strike"], "idx": ["index", "d"]}


def compact(kind: str, log=print) -> None:
    """Rebuild the per-year parquet for any year whose raw files changed."""
    out_dir = config.EOD_DIR / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = config.EOD_RAW_DIR / kind
    for ydir in sorted(p for p in raw.glob("*") if p.is_dir()):
        files = sorted(f for f in ydir.glob("*") if f.suffix in (".zip", ".csv"))
        out = out_dir / f"{ydir.name}.parquet"
        if out.exists() and out.stat().st_mtime >= max((f.stat().st_mtime for f in files), default=0):
            continue
        frames, bad = [], []
        for f in files:
            try:
                frames.append(_PARSERS[kind](f, date.fromisoformat(f.stem)))
            except Exception as e:  # a corrupt download should not sink the year
                bad.append(f"{f.name}: {e}")
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True).sort_values(_SORT[kind])
        df.to_parquet(out, index=False, compression="zstd")
        log(f"{kind} {ydir.name}: {len(frames)} days, {len(df):,} rows" + (f"; UNREADABLE: {bad}" if bad else ""))


def fetch_sector_list(log=print) -> None:
    out = config.EOD_DIR / "nifty500.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    for name, fname in [("nifty500", "ind_nifty500list.csv"), ("nifty50", "ind_nifty50list.csv")]:
        try:
            r = requests.get(f"{BASE}/content/indices/{fname}", headers=UA, timeout=30)
            if r.status_code == 200 and b"Symbol" in r.content[:200]:
                (config.EOD_DIR / f"{name}.csv").write_bytes(r.content)
        except requests.RequestException as e:
            log(f"sector list {name} not refreshed: {e}")


def ingest(since: str | None = None, fo_since: str | None = None, log=print) -> None:
    since_d = date.fromisoformat(since) if since else date(2021, 1, 1)
    fo_d = max(date.fromisoformat(fo_since) if fo_since else UDIFF_START, UDIFF_START)
    fetch_sector_list(log)
    for kind, start in (("idx", since_d), ("cm", since_d), ("fo", fo_d)):
        download(kind, start, log=log)
        compact(kind, log)
    # corporate actions (NSE) and SENSEX lot sizes (BSE): both whole-market files
    from fnolab.data import actions, bse, participants, span

    # ... NSE Clearing's SPAN risk file (latest in full, history sampled monthly) and the
    # participant-wise open interest file
    for step in (actions.ingest, bse.ingest, span.ingest, participants.ingest):
        try:
            step(log)
        except Exception as e:  # a side download must never sink the main ingest
            log(f"{step.__module__}: skipped ({type(e).__name__}: {e})")
    # per-stock delivery quantities: the whole-market "full bhavcopy", one file per cash-market session
    try:
        from fnolab.data import delivery

        delivery.ingest(start=since_d, log=log)
    except Exception as e:  # a side download must never sink the main ingest
        log(f"fnolab.data.delivery: skipped ({type(e).__name__}: {e})")
    # global and macro series (FRED's public CSVs; market-wide, nothing about holdings is sent)
    try:
        from fnolab.data import macro

        macro.ingest(log=log)
    except Exception as e:  # a side download must never sink the main ingest
        log(f"fnolab.data.macro: skipped ({type(e).__name__}: {e})")
