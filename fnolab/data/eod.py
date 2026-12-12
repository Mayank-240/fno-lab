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

import numpy as np
import pandas as pd
import requests

from fnolab import config

BASE = "https://nsearchives.nseindia.com"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"}
UDIFF_START = date(2024, 1, 1)  # new-format files exist from here; older days use the legacy format
SINCE = date(2012, 3, 1)  # the index file (benchmark, India VIX) starts in late February 2012; nothing is asked for earlier
LEGACY_KIND = {"FUTIDX": "IDF", "FUTSTK": "STF", "OPTIDX": "IDO", "OPTSTK": "STO", "FUTIVX": "IDF"}
# F&O symbol -> today's name of its index in the index file, used to fill the underlying price the legacy file lacks
FO_INDEX = {"NIFTY": "Nifty 50", "MINIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank", "FINNIFTY": "Nifty Financial Services",
            "MIDCPNIFTY": "Nifty Midcap Select", "NIFTYNXT50": "Nifty Next 50", "CNXIT": "Nifty IT", "NIFTYIT": "Nifty IT",
            "NFTYMCAP50": "Nifty Midcap 50", "NIFTYMID50": "Nifty Midcap 50", "CNXINFRA": "Nifty Infrastructure",
            "NIFTYINFRA": "Nifty Infrastructure", "CNXPSE": "Nifty PSE", "NIFTYPSE": "Nifty PSE", "NIFTYCPSE": "Nifty CPSE",
            "INDIAVIX": "India VIX"}
MON = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def _url(kind: str, d: date) -> str:
    if kind == "cm":
        if d >= UDIFF_START:
            return f"{BASE}/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
        return f"{BASE}/content/historical/EQUITIES/{d.year}/{MON[d.month-1]}/cm{d:%d}{MON[d.month-1]}{d.year}bhav.csv.zip"
    if kind == "fo":
        if d >= UDIFF_START:
            return f"{BASE}/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
        return f"{BASE}/content/historical/DERIVATIVES/{d.year}/{MON[d.month-1]}/fo{d:%d}{MON[d.month-1]}{d.year}bhav.csv.zip"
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


def _same_day(stamp, d: date, fmt: str, what: str) -> None:
    """The archive sometimes serves another day's file under a day's name: refuse it rather than misdate it."""
    got = pd.to_datetime(str(stamp).strip(), format=fmt, errors="coerce")
    if pd.isna(got):  # a few files write the year with two digits (13-Jul-20)
        got = pd.to_datetime(str(stamp).strip(), format=fmt.replace("%Y", "%y"), errors="coerce")
    if pd.isna(got) or got.date() != d:
        raise ValueError(f"{what} file is dated {stamp!r}, not {d}")


def _parse_cm(p: Path, d: date) -> pd.DataFrame:
    df = _read_zip_csv(p)
    if "TckrSymb" not in df.columns and "TIMESTAMP" in df.columns and len(df):
        _same_day(df["TIMESTAMP"].iloc[0], d, "%d-%b-%Y", "stock")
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


def _parse_fo_legacy(df: pd.DataFrame, d: date) -> pd.DataFrame:
    """The pre-2024 file. Checked against the new format on a day that has both (2024-06-11): prices, open interest
    and its change are identical, CONTRACTS equals the new file's traded volume, and VAL_INLAKH x 100,000 equals its
    turnover. It has no lot size (left empty) and no underlying price (filled in `compact` from the cash and index files)."""
    df.columns = [c.strip() for c in df.columns]
    if len(df):
        _same_day(df["TIMESTAMP"].iloc[0], d, "%d-%b-%Y", "F&O")
    text = {c: df[c].astype(str).str.strip() for c in ("INSTRUMENT", "SYMBOL", "EXPIRY_DT", "OPTION_TYP")}
    kind = text["INSTRUMENT"].map(LEGACY_KIND)
    expiry = pd.to_datetime(text["EXPIRY_DT"], format="%d-%b-%Y", errors="coerce")
    if expiry.isna().any():  # a few files write the year with two digits (31-May-12)
        expiry = expiry.fillna(pd.to_datetime(text["EXPIRY_DT"], format="%d-%b-%y", errors="coerce"))
    if expiry[kind.notna()].isna().any():  # footnote rows and other instruments are dropped below
        raise ValueError("unreadable expiry dates")
    fut = kind.isin(["IDF", "STF"])
    out = pd.DataFrame({
        "d": pd.Timestamp(d), "kind": kind, "symbol": text["SYMBOL"],
        "expiry": expiry,
        "strike": _num(df["STRIKE_PR"]).where(~fut), "cp": text["OPTION_TYP"].where(text["OPTION_TYP"].isin(["CE", "PE"])),
        "o": _num(df["OPEN"]), "h": _num(df["HIGH"]), "l": _num(df["LOW"]), "c": _num(df["CLOSE"]),
        "settle": _num(df["SETTLE_PR"]), "underlying": np.nan, "oi": _num(df["OPEN_INT"]), "chg_oi": _num(df["CHG_IN_OI"]), "volume": _num(df["CONTRACTS"]),
        "turnover": _num(df["VAL_INLAKH"]) * 1e5, "lot": pd.array([pd.NA] * len(df), dtype="Int64"),
    })
    # American-style stock options of the time are listed as CA/PA: keep them as calls and puts
    amer = text["OPTION_TYP"].map({"CA": "CE", "PA": "PE"})
    out["cp"] = out["cp"].fillna(amer)
    out = out[out["kind"].notna()].reset_index(drop=True)
    return out.astype({"oi": "int64", "chg_oi": "int64", "volume": "int64"})


def _parse_fo(p: Path, d: date) -> pd.DataFrame:
    df = _read_zip_csv(p)
    if "TckrSymb" not in df.columns:
        return _parse_fo_legacy(df, d)
    out = pd.DataFrame({
        "d": pd.Timestamp(d), "kind": df["FinInstrmTp"], "symbol": df["TckrSymb"],
        "expiry": pd.to_datetime(df["XpryDt"]), "strike": df["StrkPric"], "cp": df["OptnTp"],
        "o": df["OpnPric"], "h": df["HghPric"], "l": df["LwPric"], "c": df["ClsPric"],
        "settle": df["SttlmPric"], "underlying": df["UndrlygPric"], "oi": df["OpnIntrst"],
        "chg_oi": df["ChngInOpnIntrst"], "volume": df["TtlTradgVol"], "turnover": df["TtlTrfVal"],
        "lot": df["NewBrdLotQty"].astype("Int64"),
    })
    return out


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


_NIFTY_X = ("Auto", "Bank", "Commodities", "Energy", "FMCG", "IT", "Infrastructure", "MNC", "Media", "Metal", "PSE",
            "PSU Bank", "Pharma", "Realty", "100", "200", "500")
INDEX_ALIASES: dict[str, str] = {
    **{f"CNX {x}": f"Nifty {x}" for x in _NIFTY_X},
    "S&P CNX Nifty": "Nifty 50", "CNX Nifty": "Nifty 50", "S&P CNX 500": "Nifty 500",
    "CNX Nifty Junior": "Nifty Next 50", "CNX Finance": "Nifty Financial Services",
    "CNX Service Sector": "Nifty Services Sector", "CNX Consumption": "Nifty India Consumption",
    "CNX Dividend Opportunities": "Nifty Dividend Opportunities 50", "NIFTY Midcap 50": "Nifty Midcap 50",
    "CNX Midcap": "NIFTY Midcap 100", "Nifty Midcap 100": "NIFTY Midcap 100", "Nifty Free Float Midcap 100": "NIFTY Midcap 100",
    "CNX Smallcap": "NIFTY Smallcap 100", "Nifty Smallcap 100": "NIFTY Smallcap 100",
    "Nifty Free Float Smallcap 100": "NIFTY Smallcap 100",
    "CPSE": "Nifty CPSE", "CNX Alpha Index": "Nifty Alpha 50", "CNX High Beta": "Nifty High Beta 50",
    "CNX Low Volatility": "Nifty Low Volatility 50", "NV 20": "Nifty50 Value 20",
}


def index_name(name: str) -> str:
    """Today's name for an index. NSE renamed its indices twice ("S&P CNX Nifty" -> "CNX Nifty" -> "Nifty 50");
    without this an index's history would stop at each rename."""
    n = " ".join(str(name).split())
    return INDEX_ALIASES.get(n, n)


def _parse_idx(p: Path, d: date) -> pd.DataFrame:
    df = pd.read_csv(p)
    if len(df):
        _same_day(str(df["Index Date"].iloc[0]).replace("/", "-"), d, "%d-%m-%Y", "index")  # 22-07-2014 or 22/07/2014
    return pd.DataFrame({
        "d": pd.Timestamp(d), "index": df["Index Name"].map(index_name),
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
        if kind == "idx":  # two old names of one index can share a day
            df = df.drop_duplicates(["index", "d"])
        if kind == "fo" and df["underlying"].isna().any():
            df = _fill_underlying(df, ydir.name)
        df.to_parquet(out, index=False, compression="zstd")
        log(f"{kind} {ydir.name}: {len(frames)} days, {len(df):,} rows" + (f"; UNREADABLE: {bad}" if bad else ""))


def _fill_underlying(df: pd.DataFrame, year: str) -> pd.DataFrame:
    """Legacy F&O rows carry no underlying price: use the stock's cash close (EQ series) or the index close of the
    same day, which is what the new file's own column holds (checked on 2024-06-11: equal for every index, within
    about a rupee for stocks). Symbols with neither (foreign indices) stay empty."""
    cm, idx = config.EOD_DIR / "cm" / f"{year}.parquet", config.EOD_DIR / "idx" / f"{year}.parquet"
    px = []
    if cm.exists():
        c = pd.read_parquet(cm, columns=["d", "symbol", "series", "c"])
        px.append(c[c["series"] == "EQ"][["d", "symbol", "c"]])
    if idx.exists():
        i = pd.read_parquet(idx, columns=["d", "index", "c"])
        for sym, name in FO_INDEX.items():
            px.append(i[i["index"] == name][["d", "c"]].assign(symbol=sym))
    if not px:
        return df
    px = pd.concat(px, ignore_index=True).dropna(subset=["c"]).drop_duplicates(["d", "symbol"]).rename(columns={"c": "_px"})
    px["d"] = px["d"].astype(df["d"].dtype)
    df = df.merge(px, on=["d", "symbol"], how="left")
    df["underlying"] = df["underlying"].fillna(df.pop("_px"))
    return df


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
    since_d = date.fromisoformat(since) if since else SINCE
    fo_d = date.fromisoformat(fo_since) if fo_since else SINCE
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
