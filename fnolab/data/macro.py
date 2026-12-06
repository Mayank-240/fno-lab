"""Global and macroeconomic series, aligned to what was known at each Indian session's close (15:30 IST).

Sources (all free, public, no login, no key; nothing about the user is ever sent):
* FRED's public CSV endpoint, https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>&cosd=<start>.
  FRED does not answer requests that pretend to be a browser, so the request carries the plain default
  `python-requests/x.y` User-Agent. Some series (S&P 500, the high-yield spread) are served only as a rolling
  window, so each download is MERGED into what is already stored rather than replacing it.
* Files this project already holds from NSE: India VIX (data/eod/idx), the rupee rate implied by
  Nifty 50 / Nifty50 USD (data/eod/idx) and the GOLDBEES gold ETF close (data/eod/cm).

Storage: data/eod/macro/series.parquet (key, d, value) for the downloaded series, state.json beside it.

Alignment: `aligned(index)` gives, for each Indian session D, the last value that was PUBLIC by 15:30 IST on D.
Each series has a timing class; an observation dated d becomes usable on the first session on or after its
"available" date a(d). For each session the value used is the latest observation with a(d) <= D (an as-of join;
never interpolated; NaN before a series starts).

  asia_same_day      a(d) = d. Markets that close before 15:30 IST on the same calendar day (Tokyo closes at
                     15:30 JST = 12:00 IST).
  india_same_day     a(d) = d. NSE's own end-of-day values for session d (India VIX, the GOLDBEES close).
  fx_reference       a(d) = d. The rupee rate implied by NSE's Nifty50 USD index. The implied rate is flat
                     exactly on Indian interbank-FX holidays when equities trade (1 April every year, Muhurat and
                     Saturday special sessions, Maharashtra bank holidays), and it does not contain moves that
                     happened at 19:00 IST (US CPI, 10 Nov 2022) while FRED's New York noon rate does. That fits
                     an Indian-day reference fixing (FBIL publishes its reference rate at about 13:30 IST), so the
                     value for d is treated as known by d's close. This is an inference from the data, not a
                     documented NSE statement.
  us_prev_day        a(d) = d + 1 calendar day. US and European closes happen after India's close on the same
                     date, so session D may use values dated up to D-1. A Monday session therefore sees Friday's
                     US close; the session after a US holiday sees the last US trading day before it; the first
                     session after an Indian holiday sees the latest US close before it. Applies to market prices
                     whose close is public the moment it happens (indices, VIX, Treasury yields, crude spot,
                     the Fed target, which is announced at 14:00 ET the day before it takes effect). FRED's own
                     later posting time is not treated as the publication time for these.
  us_late_release    a(d) = next weekday after d, plus 1 day. Values that exist only once their compiler
                     publishes them and arrive after India's close on the next day (ICE BofA high-yield spread:
                     the 3 Dec value was posted on 4 Dec at 09:21 CST = 20:51 IST). A Thursday value is first used
                     on Monday.
  weekly_release     a(d) = Wednesday of the week after d's week. The Fed's broad dollar index is a Fed
                     computation released weekly (Mondays, H.10), covering the previous week. Wednesday leaves a
                     day of margin for a Monday holiday. Assumption based on the observed release pattern.
  monthly_release    a(d) = 1st day of the second month after the reference month M (October -> 1 December).
                     ASSUMPTION: no release calendar is downloaded. The OECD monthly figures used here were posted
                     on FRED on 16 Nov 2026 for October; the 1st of M+2 is a conservative fixed lag.
  quarterly_release  a(d) = 1st day of the fourth month after the quarter ends (Apr-Jun -> 1 October).
                     ASSUMPTION: MOSPI publishes Indian GDP about two months after the quarter; FRED/OECD later.

Staleness guard: a daily value whose observation date is more than `stale_days` (10 by default; 16 for the
weekly-released dollar index) calendar days older than the session gives NaN. A monthly value whose available
date is more than 62 days before the session (a missed release), or a quarterly one more than 155 days, gives NaN.

Monthly and quarterly figures are FRED's latest vintage: revisions made after the first release are not undone.

Derived `*_chg` columns are the change of the source over ITS OWN previous observation (a US session's move, for
example), aligned with the same timing as their parent, so "the S&P 500's latest session" means the latest one
known at India's close. On a session where the source did not trade (a Japanese holiday), the latest known change
repeats; it is not new information.
"""
from __future__ import annotations

import io
import json
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from fnolab import config

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_START = "2015-01-01"
UA = {"User-Agent": requests.utils.default_user_agent()}  # generic; FRED refuses browser-like agents
# Nifty 50 / Nifty50 USD x this = rupees per dollar. Measured on 2026-12-06 as the median of FRED DEXINUS divided by
# the ratio over 1,385 common days 2021-2026 (std 0.04, the noise being the gap between New York noon and India's
# fixing). It is a fixed scale from the index's base date: percentage changes and highs/lows do not depend on it.
NSE_USD_SCALE = 34.6468

_D, _M, _Q = "daily", "monthly", "quarterly"


def _c(label, unit, source, frequency, timing, note, *, fred=None, local=None, parent=None, change=None, stale_days=10):
    return {"label": label, "unit": unit, "source": source, "frequency": frequency, "timing": timing, "note": note,
            "fred": fred, "local": local, "parent": parent, "change": change, "stale_days": stale_days}


COLUMNS: dict[str, dict] = {
    "usdinr": _c("US dollar in rupees (rupee weakens when this rises)", "rupees per dollar",
                 "NSE: Nifty 50 / Nifty50 USD (data/eod/idx)", _D, "fx_reference",
                 f"Derived: Nifty 50 close / Nifty50 USD close x {NSE_USD_SCALE} (fixed scale). Tracks FRED's DEXINUS "
                 "to within 0.1% on most days; NSE's rate is an Indian-day fixing.", local="usdinr"),
    "dollar": _c("US dollar against a broad basket (Fed broad index)", "index, Jan 2006 = 100",
                 "FRED DTWEXBGS (Federal Reserve H.10)", _D, "weekly_release",
                 "Published weekly by the Fed; used from the Wednesday after each week. Staleness limit 16 days.",
                 fred="DTWEXBGS", stale_days=16),
    "us10y": _c("US 10-year Treasury yield", "% a year", "FRED DGS10 (US Treasury)", _D, "us_prev_day",
                "Constant-maturity yield at the US close.", fred="DGS10"),
    "us2y": _c("US 2-year Treasury yield", "% a year", "FRED DGS2 (US Treasury)", _D, "us_prev_day",
               "Constant-maturity yield at the US close.", fred="DGS2"),
    "sp500": _c("S&P 500", "index points", "FRED SP500 (S&P Dow Jones Indices)", _D, "us_prev_day",
                "Price index (no dividends). FRED serves only the last ten years; older rows are kept from earlier downloads.",
                fred="SP500"),
    "sp500_chg": _c("S&P 500: change in its latest session", "%", "derived from SP500", _D, "us_prev_day",
                    "Close-to-close change over the previous US trading day.", parent="sp500", change="pct"),
    "nasdaq": _c("Nasdaq Composite", "index points", "FRED NASDAQCOM (Nasdaq)", _D, "us_prev_day",
                 "Price index.", fred="NASDAQCOM"),
    "nasdaq_chg": _c("Nasdaq Composite: change in its latest session", "%", "derived from NASDAQCOM", _D, "us_prev_day",
                     "Close-to-close change over the previous US trading day.", parent="nasdaq", change="pct"),
    "us_vix": _c("US VIX (expected S&P 500 volatility)", "index points", "FRED VIXCLS (Cboe)", _D, "us_prev_day",
                 "Close.", fred="VIXCLS"),
    "us_vix_chg": _c("US VIX: change in its latest session", "%", "derived from VIXCLS", _D, "us_prev_day",
                     "Close-to-close change.", parent="us_vix", change="pct"),
    "brent": _c("Brent crude oil (spot, Europe)", "US dollars per barrel", "FRED DCOILBRENTEU (EIA)", _D, "us_prev_day",
                "Spot assessment at the London close, after India's close. FRED posts EIA prices a few days late; the "
                "price itself is public on the day.", fred="DCOILBRENTEU"),
    "wti": _c("WTI crude oil (spot, Cushing)", "US dollars per barrel", "FRED DCOILWTICO (EIA)", _D, "us_prev_day",
              "Spot price at the US close.", fred="DCOILWTICO"),
    "nikkei": _c("Nikkei 225 (Tokyo)", "index points", "FRED NIKKEI225 (Nikkei Inc.)", _D, "asia_same_day",
                 "Tokyo closes at 12:00 IST, before India's close on the same day.", fred="NIKKEI225"),
    "nikkei_chg": _c("Nikkei 225: change in its latest session", "%", "derived from NIKKEI225", _D, "asia_same_day",
                     "Close-to-close change; normally the same day as the Indian session.", parent="nikkei", change="pct"),
    "hy_spread": _c("US high-yield bond spread (ICE BofA)", "percentage points over Treasuries",
                    "FRED BAMLH0A0HYM2 (ICE Data Indices)", _D, "us_late_release",
                    "Option-adjusted spread. FRED serves only about three years; older rows are kept from earlier downloads.",
                    fred="BAMLH0A0HYM2"),
    "fed_target": _c("US Fed funds target rate (upper bound)", "% a year", "FRED DFEDTARU (Federal Reserve)", _D,
                     "us_prev_day", "Dated by the day it takes effect (the day after the decision); used a day later.",
                     fred="DFEDTARU"),
    "gold": _c("Gold in rupees (GOLDBEES ETF close)", "rupees per unit", "NSE cash market: GOLDBEES (data/eod/cm)", _D,
               "india_same_day", "Gold priced in rupees, so it includes the rupee's own move, and the ETF can trade at a "
               "small premium or discount to its gold holdings. FRED's LBMA gold series no longer exist.", local="gold"),
    "india_vix": _c("India VIX", "index points", "NSE indices file (data/eod/idx)", _D, "india_same_day",
                    "Close.", local="india_vix"),
    "india_vix_chg": _c("India VIX: change in the day", "%", "derived from India VIX", _D, "india_same_day",
                        "Close-to-close change.", parent="india_vix", change="pct"),
    "in_callrate": _c("India interbank call money rate (monthly average)", "% a year",
                      "FRED IRSTCI01INM156N (OECD Main Economic Indicators)", _M, "monthly_release",
                      "Monthly average of the overnight call rate. It follows the RBI's policy rate but is NOT the policy "
                      "rate. Used from the 1st of the second month after the reference month (assumed lag; October's "
                      "value was posted on 16 Nov 2026).", fred="IRSTCI01INM156N"),
    "in_callrate_chg": _c("India call money rate: change at the latest release", "percentage points",
                          "derived from IRSTCI01INM156N", _M, "monthly_release",
                          "Latest monthly average minus the one before.", parent="in_callrate", change="diff"),
    "in_10y": _c("India 10-year government bond yield (monthly average)", "% a year",
                 "FRED INDIRLTLT01STM (OECD Main Economic Indicators)", _M, "monthly_release",
                 "Monthly average. Same assumed lag as the call rate.", fred="INDIRLTLT01STM"),
    "in_gdp": _c("India real GDP growth (year on year)", "%", "FRED INDGDPRQPSMEI (OECD, from MOSPI)", _Q,
                 "quarterly_release", "Dated by the quarter's first day. Used from the 1st of the fourth month after the "
                 "quarter ends (assumed lag; MOSPI releases about two months after the quarter). Latest vintage: "
                 "later revisions are included.", fred="INDGDPRQPSMEI"),
}

DROPPED = {
    "DEXINUS": "FRED's USD/INR is the New York noon rate (after India's close) and is posted weekly with a lag "
               "(last value 2026-11-23 on 2026-12-06); replaced by NSE's same-day rate.",
    "DFF": "Effective fed funds rate is published the next morning New York time; the target (DFEDTARU) carries the "
           "same decisions without that lag.",
    "T10Y2Y": "Redundant: the 2s10s curve is computed from DGS10 and DGS2.",
    "GOLDAMGBD228NLBM / GOLDPMGBD228NLBM": "LBMA gold on FRED returns 404 (removed). Gold comes from the GOLDBEES ETF instead.",
    "stooq.com": "Answers automated requests with a JavaScript challenge page, so no CSV can be fetched; not used.",
    "Other Asian indices (Hang Seng, KOSPI, Shanghai)": "FRED carries the Nikkei 225 but, as far as checked (not an "
        "exhaustive search), no other Asian equity index; stooq is blocked; no other allowed source tried.",
    "India CPI": "FRED's OECD series end in 2025-03 (CPALTT01INM659N, INDCPIALLMINMEI) and 2023-11 "
                 "(INDCPALTT01IXNBM). MOSPI's public API was probed: its 2012-base series stops at December 2025 and "
                 "the 2024-base series returned no rows; MOSPI is also not on this project's allowed-source list.",
    "India repo rate": "FRED INTDSRINM193N ends 2022-07. RBI's home page shows only the current rate (no history); "
                       "RBI's DBIE data portal is a JavaScript application. No usable history.",
    "India industrial production": "FRED INDPROINDMISMEI ends 2023-01.",
}

DAILY_STALE = 10
MONTHLY_STALE = 62
QUARTERLY_STALE = 155


def out_dir() -> Path:
    return config.EOD_DIR / "macro"


def series_file() -> Path:
    return out_dir() / "series.parquet"


def state_file() -> Path:
    return out_dir() / "state.json"


# ---------------------------------------------------------------- download

def parse_fred(text: str) -> pd.Series:
    """FRED graph CSV -> float Series indexed by date. Missing values ('' or '.') are dropped."""
    head = text.lstrip()[:40]
    if not (head.startswith("observation_date,") or head.startswith("DATE,")):
        raise ValueError("not a FRED CSV (got: " + head.replace("\n", " ")[:30] + ")")
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    d = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    v = pd.to_numeric(df.iloc[:, 1].str.strip().replace({".": ""}), errors="coerce")
    s = pd.Series(v.to_numpy(), index=pd.DatetimeIndex(d, name="d"), dtype=float)
    return s[s.index.notna() & s.notna()].sort_index()


def _fetch_fred(sid: str, session: requests.Session) -> pd.Series:
    last = None
    for attempt in range(3):
        try:
            r = session.get(FRED_URL, params={"id": sid, "cosd": FRED_START}, headers=UA, timeout=60)
            if r.status_code == 200:
                return parse_fred(r.text)
            last = f"HTTP {r.status_code}"
            if r.status_code == 404:
                break
        except (requests.RequestException, ValueError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(last or "failed")


def ingest(log=print) -> dict:
    """Download every FRED series (from FRED_START), merge into the stored table, write state. Small: ~15 requests."""
    out_dir().mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(series_file()) if series_file().exists() else pd.DataFrame(columns=["key", "d", "value"])
    frames, state = [], {"fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "series": {}}
    with requests.Session() as s:
        for key, meta in COLUMNS.items():
            if not meta["fred"]:
                continue
            prev = old[old["key"] == key]
            try:
                new = _fetch_fred(meta["fred"], s)
                status = "ok"
            except Exception as e:
                new, status = pd.Series(dtype=float), f"error: {e}"
            keep = prev[~prev["d"].isin(new.index)] if len(prev) else prev
            merged = pd.concat([keep, pd.DataFrame({"key": key, "d": new.index, "value": new.to_numpy()})], ignore_index=True)
            merged = merged.sort_values("d")
            frames.append(merged)
            state["series"][key] = {"id": meta["fred"], "status": status, "rows": int(len(merged)),
                                    "first": str(merged["d"].min().date()) if len(merged) else None,
                                    "last": str(merged["d"].max().date()) if len(merged) else None}
            log(f"macro {key} ({meta['fred']}): {status}, {len(new)} fetched, last {state['series'][key]['last']}")
            time.sleep(1.0)
    table = pd.concat(frames, ignore_index=True) if frames else old
    table["d"] = pd.to_datetime(table["d"])
    table["value"] = table["value"].astype(float)
    tmp = series_file().with_suffix(".part")
    table.to_parquet(tmp, index=False)
    tmp.rename(series_file())
    state_file().write_text(json.dumps(state, indent=1))
    clear_cache()
    errors = [k for k, v in state["series"].items() if v["status"] != "ok"]
    if errors:
        log(f"macro: failed {errors}")
    return state


# ---------------------------------------------------------------- reading

def clear_cache() -> None:
    _table.cache_clear()
    raw.cache_clear()


@lru_cache(maxsize=1)
def _table() -> pd.DataFrame:
    if not series_file().exists():
        return pd.DataFrame(columns=["key", "d", "value"])
    return pd.read_parquet(series_file())


def _local(name: str) -> pd.Series:
    from fnolab.analysis import prices

    if name == "india_vix":
        h = prices.index_history("India VIX")
        return pd.Series(h["c"].to_numpy(float), index=pd.DatetimeIndex(h["d"]))
    if name == "usdinr":
        a = prices.index_history("Nifty 50").set_index("d")["c"]
        b = prices.index_history("Nifty50 USD").set_index("d")["c"]
        r = (a / b.replace(0, np.nan)).dropna() * NSE_USD_SCALE
        return pd.Series(r.to_numpy(float), index=pd.DatetimeIndex(r.index))
    if name == "gold":
        h = prices.history("GOLDBEES")
        if h.empty:
            return pd.Series(dtype=float)
        return pd.Series(h["adj_c"].to_numpy(float), index=pd.DatetimeIndex(h["d"]))
    raise KeyError(name)


@lru_cache(maxsize=64)
def raw(key: str) -> pd.Series:
    """The series on the source's own dates (a FRED monthly value is dated the 1st of its month), NaN-free, sorted."""
    meta = COLUMNS[key]
    if meta["parent"]:
        p = raw(meta["parent"])
        s = p.pct_change() * 100 if meta["change"] == "pct" else p.diff()
    elif meta["local"]:
        s = _local(meta["local"])
    else:
        t = _table()
        t = t[t["key"] == key]
        s = pd.Series(t["value"].to_numpy(float), index=pd.DatetimeIndex(t["d"]))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index.name = "d"
    return s.replace([np.inf, -np.inf], np.nan).dropna()


def available_dates(dates: pd.DatetimeIndex, timing: str) -> pd.DatetimeIndex:
    """First calendar date on which an observation dated `dates` may be used by an Indian session (see docstring)."""
    d = pd.DatetimeIndex(dates).normalize()
    if timing in ("asia_same_day", "india_same_day", "fx_reference"):
        return d
    if timing == "us_prev_day":
        return d + pd.Timedelta(days=1)
    if timing == "us_late_release":
        return d + pd.offsets.BDay(1) + pd.Timedelta(days=1)
    if timing == "weekly_release":
        monday = d - pd.to_timedelta(d.day_of_week, unit="D")
        return monday + pd.Timedelta(days=9)  # Wednesday of the next week
    if timing == "monthly_release":
        return d.to_period("M").to_timestamp() + pd.DateOffset(months=2)
    if timing == "quarterly_release":
        return d.to_period("Q").to_timestamp() + pd.DateOffset(months=6)
    raise ValueError(timing)


def align_series(s: pd.Series, index: pd.DatetimeIndex, timing: str, frequency: str = "daily",
                 stale_days: int = DAILY_STALE) -> np.ndarray:
    """As-of join of one raw series onto session dates under a timing class. Pure function (used by the tests)."""
    idx = pd.DatetimeIndex(index).normalize()
    out = np.full(len(idx), np.nan)
    s = s.dropna().sort_index()
    if s.empty or len(idx) == 0:
        return out
    obs = pd.DatetimeIndex(s.index).normalize()
    avail = available_dates(obs, timing)
    order = np.argsort(avail.values, kind="stable")  # every rule is monotone, this is only a safeguard
    avail, obs, vals = avail.values[order], obs.values[order], s.to_numpy(float)[order]
    pos = np.searchsorted(avail, idx.values, side="right") - 1
    ok = pos >= 0
    p = np.where(ok, pos, 0)
    if frequency == "daily":
        age = (idx.values - obs[p]) / np.timedelta64(1, "D")
        ok &= age <= stale_days
    else:
        limit = MONTHLY_STALE if frequency == "monthly" else QUARTERLY_STALE
        age = (idx.values - avail[p]) / np.timedelta64(1, "D")
        ok &= age <= limit
    out[ok] = vals[p[ok]]
    return out


def aligned(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Columns m_<key> on the given Indian session dates, each holding only what was public by that session's close.
    Never raises: a series that cannot be read is all NaN."""
    index = pd.DatetimeIndex(index)
    cols = {}
    for key, meta in COLUMNS.items():
        try:
            cols[f"m_{key}"] = align_series(raw(key), index, meta["timing"], meta["frequency"], meta["stale_days"])
        except Exception:
            cols[f"m_{key}"] = np.full(len(index), np.nan)
    return pd.DataFrame(cols, index=index)


def coverage() -> list[dict]:
    today = pd.Timestamp.today().normalize()
    out = []
    for key, meta in COLUMNS.items():
        try:
            s = raw(key)
        except Exception:
            s = pd.Series(dtype=float)
        out.append({"key": key, "label": meta["label"], "source": meta["source"], "frequency": meta["frequency"],
                    "timing": meta["timing"], "first": str(s.index.min().date()) if len(s) else None,
                    "last": str(s.index.max().date()) if len(s) else None, "count": int(len(s)),
                    "days_since_last": int((today - s.index.max()).days) if len(s) else None})
    return out
