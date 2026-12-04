"""Exchange SPAN risk-parameter files from NSE Clearing (whole-market, one zip per day).

Two things are kept from them:
  * params.parquet - per sampled date and symbol: the exchange's price scan range and
    volatility scan range. The backtester's margin estimate is calibrated to these.
  * contracts-<date>.parquet - for the LATEST file only: every contract's 16-scenario
    risk array, so margin for positions you hold today is the exchange's own arithmetic.

Files are 3-10 MB zipped and up to 50 MB of XML, so history is sampled (first session of
each month, from 2018), downloaded one at a time with pauses, parsed and discarded.
File layout and the SPAN arithmetic were cross-checked against the MIT-licensed
`marginism` package (github.com/marketcalls/marginism); no code is copied from it.
"""
from __future__ import annotations

import io
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests

from fnolab import config
from fnolab.data.eod import UA

BASE = "https://nsearchives.nseindia.com/archives/nsccl/span"
A = [f"a{i}" for i in range(1, 17)]


def span_dir() -> Path:
    return config.DATA_DIR / "span"


def _params_file() -> Path:
    return span_dir() / "params.parquet"


def fetch(d: date, session: requests.Session | None = None) -> bytes | None:
    """End-of-day file for d, or None if the exchange has none (holiday, not yet published)."""
    s = session or requests
    for attempt in range(3):
        try:
            r = s.get(f"{BASE}/nsccl.{d:%Y%m%d}.s.zip", headers=UA, timeout=120)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 404:
            return None
        if r.status_code == 200 and len(r.content) > 100_000:
            return r.content
        time.sleep(5 * (attempt + 1))
    return None


def parse(zip_bytes: bytes, contracts: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(params, contracts, spreads). With contracts=False only the small tables are built,
    though the whole file is still read because commodity definitions sit at the end."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        raw = z.open(next(n for n in z.namelist() if n.lower().endswith(".spn")))
        prm, con, spr, spot = {}, [], [], {}
        for _, el in ET.iterparse(raw, events=("end",)):
            tag = el.tag
            if tag == "phyPf":
                phy = el.find("phy")
                if phy is not None:
                    spot[el.findtext("pfCode")] = float(phy.findtext("p") or 0)
                el.clear()
            elif tag == "futPf":
                sym = el.findtext("pfCode")
                for fut in el.findall("fut"):
                    sr, ra = fut.find("scanRate"), fut.find("ra")
                    if sr is not None and sym not in prm:
                        prm[sym] = {"symbol": sym, "price_scan": float(sr.findtext("priceScan") or 0),
                                    "vol_scan": float(sr.findtext("volScan") or 0)}
                    if contracts and ra is not None:
                        vals = [float(a.text) for a in ra.findall("a")]
                        if len(vals) == 16:
                            con.append((sym, "FUT", fut.findtext("pe"), 0.0, "", float(fut.findtext("p") or 0),
                                        float(ra.findtext("d") or 1.0), *vals))
                el.clear()
            elif tag == "oopPf":
                if contracts:
                    sym = el.findtext("pfCode")
                    for series in el.findall("series"):
                        pe = series.findtext("pe")
                        for opt in series.findall("opt"):
                            ra = opt.find("ra")
                            if ra is None:
                                continue
                            vals = [float(a.text) for a in ra.findall("a")]
                            if len(vals) == 16:
                                o = opt.findtext("o")
                                con.append((sym, "OPT", pe, float(opt.findtext("k") or 0), "CE" if o == "C" else "PE",
                                            float(opt.findtext("p") or 0), float(ra.findtext("d") or 0), *vals))
                el.clear()
            elif tag == "ccDef":
                sym = el.findtext("cc")
                som = 0.0
                for rate in el.iterfind("somTiers/tier/rate"):
                    som = max(som, float(rate.findtext("val") or 0))
                if sym in prm:
                    prm[sym]["som_rate"] = som
                for ds in el.findall("dSpread"):
                    legs = [(leg.findtext("pe") or leg.findtext("tn") or "", leg.findtext("rs") or "", float(leg.findtext("i") or 1))
                            for leg in ds.iter("pLeg")] or [(leg.findtext("pe") or "", leg.findtext("rs") or "", float(leg.findtext("i") or 1)) for leg in ds.iter("tLeg")]
                    rate = ds.find("rate")
                    spr.append((sym, int(ds.findtext("spread") or 0), ds.findtext("chargeMeth") or "F",
                                float(rate.findtext("val") or 0) if rate is not None else 0.0,
                                legs[0][0] if legs else "", legs[1][0] if len(legs) > 1 else ""))
                el.clear()
    params = pd.DataFrame(prm.values())
    if len(params):
        params["spot"] = params["symbol"].map(spot)
        params["price_scan_pct"] = params["price_scan"] / params["spot"] * 100
        params["som_rate"] = params.get("som_rate", 0.0)
    cdf = pd.DataFrame(con, columns=["symbol", "kind", "expiry", "strike", "cp", "price", "delta", *A])
    if len(cdf):
        cdf["expiry"] = pd.to_datetime(cdf["expiry"], format="%Y%m%d", errors="coerce")
    sdf = pd.DataFrame(spr, columns=["symbol", "priority", "method", "rate", "leg_a", "leg_b"])
    return params, cdf, sdf


def sample_dates(sessions: list[date], since: date) -> list[date]:
    """First session of each month from `since`, plus the latest session."""
    out, seen = [], set()
    for d in sessions:
        if d >= since and (d.year, d.month) not in seen:
            seen.add((d.year, d.month))
            out.append(d)
    if sessions and sessions[-1] not in out:
        out.append(sessions[-1])
    return out


def all_sessions() -> list[date]:
    """NSE sessions: the index file's dates (2021 on) plus, before that, the minute archive's days."""
    from fnolab.data.status import nse_sessions

    days = set(nse_sessions())
    try:
        from fnolab.data.minute import trading_days

        first = min(days) if days else date.max
        days |= {d for d in trading_days("NIFTY") if d < first}
    except Exception:  # no minute cache: history simply starts with the index file
        pass
    return sorted(days)


def ingest(log=print, since: date = date(2018, 1, 1), pause: float = 2.0, limit: int | None = None) -> dict:
    """Bring params.parquet up to date and refresh the latest contract table."""

    span_dir().mkdir(parents=True, exist_ok=True)
    have = pd.read_parquet(_params_file()) if _params_file().exists() else pd.DataFrame()
    done = set(pd.to_datetime(have["d"]).dt.date) if len(have) else set()
    sessions = all_sessions()
    todo = [d for d in sample_dates(sessions, since) if d not in done]
    latest = sessions[-1] if sessions else None
    if limit:
        todo = todo[-limit:]
    counts = {"new": 0, "none": 0}
    frames = [have] if len(have) else []
    with requests.Session() as s:
        for k, d in enumerate(todo):
            raw = fetch(d, s)
            if raw is None:
                counts["none"] += 1
                continue
            want_contracts = d == latest
            params, cdf, sdf = parse(raw, want_contracts)
            params.insert(0, "d", pd.Timestamp(d))
            frames.append(params)
            if want_contracts and len(cdf):
                for old in span_dir().glob("contracts-*.parquet"):
                    old.unlink()
                for old in span_dir().glob("spreads-*.parquet"):
                    old.unlink()
                cdf.to_parquet(span_dir() / f"contracts-{d}.parquet", index=False, compression="zstd")
                sdf.to_parquet(span_dir() / f"spreads-{d}.parquet", index=False)
            counts["new"] += 1
            pd.concat(frames, ignore_index=True).sort_values(["d", "symbol"]).to_parquet(_params_file(), index=False)
            if k % 6 == 0:
                log(f"  span: {k + 1}/{len(todo)} files")
            time.sleep(pause)
    clear_cache()
    log(f"span: {counts}; scan ranges for {len(done) + counts['new']} dates")
    return counts


# ---------------------------------------------------------------- lookups


def clear_cache() -> None:
    scan_params.cache_clear()
    latest_contracts.cache_clear()
    params_before.cache_clear()


@lru_cache(maxsize=1)
def scan_params() -> pd.DataFrame:
    if not _params_file().exists():
        return pd.DataFrame(columns=["d", "symbol", "price_scan_pct", "vol_scan"])
    return pd.read_parquet(_params_file()).sort_values("d")


@lru_cache(maxsize=512)
def params_before(symbol: str, on: date) -> dict | None:
    """Scan ranges from the latest sampled file dated strictly BEFORE `on` (no look-ahead)."""
    p = scan_params()
    p = p[(p["symbol"] == symbol) & (p["d"] < pd.Timestamp(on))]
    if p.empty:
        return None
    r = p.iloc[-1]
    return {"price_scan_pct": float(r["price_scan_pct"]), "vol_scan": float(r["vol_scan"]), "as_of": r["d"].date()}


@lru_cache(maxsize=1)
def latest_contracts() -> tuple[pd.DataFrame, pd.DataFrame, date] | None:
    files = sorted(span_dir().glob("contracts-*.parquet"))
    if not files:
        return None
    d = date.fromisoformat(files[-1].stem.split("-", 1)[1])
    sp = span_dir() / f"spreads-{d}.parquet"
    return pd.read_parquet(files[-1]), (pd.read_parquet(sp) if sp.exists() else pd.DataFrame()), d


def exchange_span(legs: list[dict]) -> dict | None:
    """Exchange SPAN for positions, from the latest file's own risk arrays.

    legs: {symbol, kind FUT/OPT (or cp), expiry, strike, cp, qty (signed units)}.
    Per symbol: scan risk (worst of the file's 16 scenarios) plus the calendar-spread charge.
    Net option value is reported separately; exposure margin is not in this file.
    """
    got = latest_contracts()
    if got is None:
        return None
    con, spreads, d = got
    total, rows, missing = 0.0, [], []
    df = pd.DataFrame(legs)
    df["expiry"] = pd.to_datetime(df["expiry"])
    for sym, g in df.groupby("symbol"):
        c = con[con["symbol"] == sym]
        losses, nov, short_units, delta_by_exp = [0.0] * 16, 0.0, 0.0, {}
        matched = 0
        for l in g.itertuples():
            is_fut = l.cp == "FUT"
            m = c[(c["kind"] == ("FUT" if is_fut else "OPT")) & (c["expiry"] == l.expiry)]
            if not is_fut:
                m = m[(m["cp"] == l.cp) & ((m["strike"] - float(l.strike)).abs() < 1e-6)]
            if m.empty:
                missing.append(f"{sym} {l.expiry.date()} {'' if is_fut else int(l.strike)} {l.cp}")
                continue
            r = m.iloc[0]
            matched += 1
            for j, a in enumerate(A):
                losses[j] += l.qty * r[a]
            delta_by_exp[l.expiry.strftime("%Y%m%d")] = delta_by_exp.get(l.expiry.strftime("%Y%m%d"), 0.0) + l.qty * r["delta"]
            if not is_fut:
                nov += l.qty * r["price"]
                short_units += abs(l.qty) if l.qty < 0 else 0
        if not matched:
            continue
        scan = max(0.0, max(losses))
        cal = 0.0
        remaining = dict(delta_by_exp)
        for s in spreads[spreads["symbol"] == sym].sort_values("priority").itertuples():
            da, db = remaining.get(s.leg_a[:8], 0.0), remaining.get(s.leg_b[:8], 0.0)
            if da == 0 or db == 0 or (da > 0) == (db > 0):
                continue
            n = min(abs(da), abs(db))
            cal += n * s.rate
            remaining[s.leg_a[:8]] = da - (1 if da > 0 else -1) * n
            remaining[s.leg_b[:8]] = db - (1 if db > 0 else -1) * n
        # Exchange definition: scan risk plus calendar charge, less net option value. Short options
        # have negative value, so their current premium is ADDED (you hold that premium as cash);
        # long options offset. "own_funds" leaves the premium out: what you must bring yourself.
        has_short = any((l.qty < 0) or (l.cp == "FUT") for l in g.itertuples())
        span = max(0.0, scan + cal - nov)
        own = (scan + cal) if has_short else 0.0
        rows.append({"symbol": sym, "scan_risk": scan, "calendar_charge": cal, "net_option_value": nov, "span": span,
                     "own_funds": own, "worst_scenario": int(max(range(16), key=lambda j: losses[j])) + 1})
        total += span
    return {"file_date": d, "span": total, "own_funds": sum(r["own_funds"] for r in rows), "by_symbol": rows, "missing": missing}
