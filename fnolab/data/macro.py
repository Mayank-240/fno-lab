"""Global and macroeconomic series, aligned to what was known at each Indian session's close (15:30 IST).

Sources (all free, public, no login, no key; nothing about the user is ever sent):
* FRED's public CSV endpoint, https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>&cosd=<start>.
  FRED does not answer requests that pretend to be a browser, so the request carries the plain default
  `python-requests/x.y` User-Agent. Some series (S&P 500, the high-yield spread) are served only as a rolling
  window, so each download is MERGED into what is already stored rather than replacing it.
* The BIS SDMX API (CSV), https://stats.bis.org/api/v1/data/<FLOW>/<KEY>?format=csv&startPeriod=<start>:
  the RBI policy repo rate (WS_CBPOL, D.IN) and India's consumer price inflation (WS_LONG_CPI, M.IN.771).
* The OECD SDMX API (CSV), https://sdmx.oecd.org/public/rest/data/<AGENCY>,<DATAFLOW>,/<KEY>?format=csvfile:
  India's industrial production index (DSD_STES@DF_INDSERV). Both answer the plain `python-requests` User-Agent.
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
  india_next_day     a(d) = d + 1 calendar day. The RBI repo rate as dated by the BIS. RBI announces rate changes
                     at about 10:00 IST and they take effect the same day, but the BIS dates some changes on the
                     announcement day and some a day later (BIS 2019-02-08, 2019-06-07, 2019-08-08, 2019-10-05 for
                     announcements on 7 Feb, 6 Jun, 7 Aug and 4 Oct 2019; the announcement dates are from memory,
                     not downloaded). Because the dating is ambiguous, a value is used from the next day: never
                     early, sometimes one or two sessions late.
  monthly_release    a(d) = 1st day of the second month after the reference month M (October -> 1 December).
                     ASSUMPTION: no release calendar is downloaded. The OECD monthly figures used here were posted
                     on FRED on 16 Nov 2026 for October; the 1st of M+2 is a conservative fixed lag. India's CPI
                     (MOSPI, about the 12th of M+1) uses this class too.
  monthly_release_late  a(d) = 1st day of the third month after the reference month (September -> 1 December).
                     India's industrial production: MOSPI historically released it about six weeks after the month
                     (around the 12th of M+2, which is AFTER the 1st of M+2), and, as recalled rather than checked,
                     about four weeks after in recent years; the OECD republishes it later still. The 1st of M+3 is a conservative fixed lag. ASSUMPTION:
                     no release calendar is downloaded.
  quarterly_release  a(d) = 1st day of the fourth month after the quarter ends (Apr-Jun -> 1 October).
                     ASSUMPTION: MOSPI publishes Indian GDP about two months after the quarter; FRED/OECD later.

Staleness guard: a daily value whose observation date is more than `stale_days` (10 by default; 16 for the
weekly-released dollar index) calendar days older than the session gives NaN. A monthly value whose available
date is more than 62 days before the session (a missed release), or a quarterly one more than 155 days, gives NaN.

The RBI repo rate (BIS) uses the daily 10-day guard: the BIS posts it with a lag of several weeks (on 2026-12-06 the
last value was 2026-10-19), so the most recent sessions are NaN rather than assuming no change since.

Monthly and quarterly figures are the publisher's latest vintage: revisions made after the first release are not
undone.

Derived `*_chg` columns are the change of the source over ITS OWN previous observation (a US session's move, for
example), aligned with the same timing as their parent, so "the S&P 500's latest session" means the latest one
known at India's close. On a session where the source did not trade (a Japanese holiday), the latest known change
repeats; it is not new information. Derived `*_yoy` columns are the % change over the same calendar month a year
earlier (NaN when that month is missing).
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
BIS_URL = "https://stats.bis.org/api/v1/data/{path}"
OECD_URL = "https://sdmx.oecd.org/public/rest/data/{path}"
SDMX_START = "2010-01-01"  # leaves a year before FRED_START for the year-on-year and change columns

_D, _M, _Q = "daily", "monthly", "quarterly"


# Values before these dates are dropped: the source's older figures are a different (spliced) series.
VALID_FROM = {"in_cpi": "2014-01-01"}  # BIS shows 5.0% for Jan 2013 against a headline of about 10.8%


def _c(label, unit, source, frequency, timing, note, *, fred=None, bis=None, oecd=None, local=None, parent=None,
       change=None, stale_days=10):
    return {"label": label, "unit": unit, "source": source, "frequency": frequency, "timing": timing, "note": note,
            "fred": fred, "bis": bis, "oecd": oecd, "local": local, "parent": parent, "change": change,
            "stale_days": stale_days}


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
    "in_repo": _c("RBI policy repo rate", "% a year", "BIS WS_CBPOL D.IN (central bank policy rates, from the RBI)", _D,
                  "india_next_day", "Daily, as dated by the BIS (the announcement day or a day later), used from the "
                  "next day. The BIS posts it several weeks late, so the latest sessions are NaN (unknown) until it "
                  "catches up, rather than assuming the RBI has not moved since.", bis="WS_CBPOL/D.IN"),
    "in_cpi": _c("India consumer price inflation (year on year)", "%", "BIS WS_LONG_CPI M.IN.771 (from MOSPI)", _M,
                 "monthly_release", "Year-on-year change as computed by the BIS from its CPI index for India. In spot "
                 "checks against headline all-India CPI (combined) prints recalled from memory, not downloaded, it "
                 "agrees within about 0.2 points for 2019-2025 (Dec 2019 7.32 vs 7.35; Oct 2025 0.04 vs 0.25) but NOT "
                 "for 2012-2013 (Jan 2013 5.0 vs about 10.8): the BIS splices other indices for older years, so "
                 "values before January 2014 are dropped (VALID_FROM). Repeats when the rounded index is flat. Dated by the "
                 "reference month; used from the 1st of the second month after (MOSPI releases about the 12th of the "
                 "next month). The BIS posts a month later than MOSPI, so on recent sessions this can show an older "
                 "month than the rule allows, and those sessions change when the BIS catches up (not look-ahead).",
                 bis="WS_LONG_CPI/M.IN.771"),
    "in_cpi_chg": _c("India CPI inflation: change at the latest release", "percentage points", "derived from BIS CPI",
                     _M, "monthly_release", "Latest year-on-year rate minus the one before.", parent="in_cpi",
                     change="diff"),
    "in_iip": _c("India industrial production index (OECD)", "index, 2015 = 100",
                 "OECD DSD_STES@DF_INDSERV IND.M.PRVM.IX.BTE.N (from MOSPI)", _M, "monthly_release_late",
                 "Industry excluding construction (mining, manufacturing, electricity), not seasonally adjusted, as "
                 "rebased by the OECD; latest vintage. Used from the 1st of the third month after the reference month "
                 "(conservative; see the timing classes).", oecd="OECD.SDD.STES,DSD_STES@DF_INDSERV,/IND.M.PRVM.IX.BTE.N._Z._Z.N"),
    "in_iip_yoy": _c("India industrial production: growth over a year earlier", "%", "derived from the OECD index", _M,
                     "monthly_release_late", "Year-on-year change of the OECD index for the same calendar month. It "
                     "tracks but does not match MOSPI's printed IIP growth (Oct 2025: -0.9 here vs about +0.4 printed, "
                     "the printed figure recalled from memory); the OECD series is rebased and revised.", parent="in_iip", change="yoy"),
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
    "India CPI (FRED, MOSPI, OECD)": "Now taken from the BIS (in_cpi). FRED's OECD series end in 2025-03 "
                 "(CPALTT01INM659N, INDCPIALLMINMEI) and 2023-11 (INDCPALTT01IXNBM). MOSPI's public API: its 2012-base "
                 "series stops at December 2025 and the 2024-base series returned no rows. The OECD's own India CPI "
                 "(DSD_PRICES@DF_PRICES_ALL, current to 2026-10) does not look like the headline index: its year-on-year "
                 "rate is 9.6% for Dec 2019 against a headline print of 7.35% (recalled, not downloaded); it is probably "
                 "the CPI for industrial workers (an inference). Not used.",
    "India repo rate (FRED, RBI)": "Now taken from the BIS (in_repo). FRED INTDSRINM193N ends 2022-07. RBI's home "
                       "page shows only the current rate; RBI's DBIE data portal is a JavaScript application.",
    "India industrial production (FRED)": "Now taken from the OECD SDMX API (in_iip). FRED INDPROINDMISMEI ends 2023-01.",
    "FII/FPI and DII daily cash flows": "Not available from an allowed source as probed on 2026-12-06. As far as "
        "known (not probed), NSE publishes its provisional FII/DII cash figures only through nseindia.com's "
        "main-site API, which needs a browser session (excluded). NSDL's FPI daily reports (fpi.nsdl.co.in/web/Reports/Latest.aspx, Archive.aspx) and "
        "NSE's archive host (nsearchives.nseindia.com) closed the connection on plain-User-Agent requests; a retry "
        "with a browser-like User-Agent was blocked by the agent session's permission system and not pursued. The NSE archive "
        "file names tried (fii_stats_*.xls, fao_participant_vol_*.csv, a guessed fii_dii_*.csv) were guesses, and "
        "fii_stats/fao_participant are derivatives files, not cash flows. SEBI was not probed.",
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


def parse_sdmx_csv(text: str) -> pd.Series:
    """One series from an SDMX CSV (BIS `format=csv`, OECD `format=csvfile`) -> float Series indexed by date.
    TIME_PERIOD may be a day (2026-10-19) or a month (2026-09 -> 2026-09-01). Missing values (NaN, '') are dropped.
    Raises ValueError for anything else, including a reply holding more than one series (a repeated period)."""
    head = text.lstrip()[:400]
    first = head.split("\n", 1)[0]
    if "TIME_PERIOD" not in first or "OBS_VALUE" not in first:
        raise ValueError("not an SDMX CSV (got: " + head.replace("\n", " ")[:30] + ")")
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    if df["TIME_PERIOD"].duplicated().any():
        raise ValueError("more than one series in the reply")
    d = pd.to_datetime(df["TIME_PERIOD"].str.strip(), format="mixed", errors="coerce")
    v = pd.to_numeric(df["OBS_VALUE"].str.strip(), errors="coerce")
    s = pd.Series(v.to_numpy(), index=pd.DatetimeIndex(d, name="d"), dtype=float)
    return s[s.index.notna() & s.notna()].sort_index()


def _request(url: str, params: dict, parse, session: requests.Session) -> pd.Series:
    last = None
    for attempt in range(3):
        try:
            r = session.get(url, params=params, headers=UA, timeout=90)
            if r.status_code == 200:
                return parse(r.text)
            last = f"HTTP {r.status_code}"
            if r.status_code == 404:
                break
        except (requests.RequestException, ValueError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(last or "failed")


def _fetch_fred(sid: str, session: requests.Session) -> pd.Series:
    return _request(FRED_URL, {"id": sid, "cosd": FRED_START}, parse_fred, session)


def _remote_id(meta: dict) -> str | None:
    """The download identifier of a series held in series.parquet, None for local and derived ones."""
    for k in ("fred", "bis", "oecd"):
        if meta.get(k):
            return f"{k}:{meta[k]}" if k != "fred" else meta[k]
    return None


def _fetch(meta: dict, session: requests.Session) -> pd.Series:
    if meta.get("fred"):
        return _fetch_fred(meta["fred"], session)
    if meta.get("bis"):
        return _request(BIS_URL.format(path=meta["bis"]), {"format": "csv", "startPeriod": SDMX_START},
                        parse_sdmx_csv, session)
    if meta.get("oecd"):
        return _request(OECD_URL.format(path=meta["oecd"]), {"format": "csvfile", "startPeriod": SDMX_START[:7]},
                        parse_sdmx_csv, session)
    raise KeyError("no remote source")


def ingest(log=print) -> dict:
    """Download every FRED, BIS and OECD series, merge into the stored table, write state. Small: ~20 requests.
    A failed download keeps the rows already stored for that series; it never affects the others."""
    out_dir().mkdir(parents=True, exist_ok=True)
    old = pd.read_parquet(series_file()) if series_file().exists() else pd.DataFrame(columns=["key", "d", "value"])
    frames, state = [], {"fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "series": {}}
    with requests.Session() as s:
        for key, meta in COLUMNS.items():
            sid = _remote_id(meta)
            if not sid:
                continue
            prev = old[old["key"] == key]
            try:
                new = _fetch(meta, s)
                status = "ok"
            except Exception as e:
                new, status = pd.Series(dtype=float), f"error: {e}"
            keep = prev[~prev["d"].isin(new.index)] if len(prev) else prev
            merged = pd.concat([keep, pd.DataFrame({"key": key, "d": new.index, "value": new.to_numpy()})], ignore_index=True)
            merged = merged.sort_values("d")
            frames.append(merged)
            state["series"][key] = {"id": sid, "status": status, "rows": int(len(merged)),
                                    "first": str(pd.Timestamp(merged["d"].min()).date()) if len(merged) else None,
                                    "last": str(pd.Timestamp(merged["d"].max()).date()) if len(merged) else None}
            log(f"macro {key} ({sid}): {status}, {len(new)} fetched, last {state['series'][key]['last']}")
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
        if meta["change"] == "yoy":
            s = yoy(p)
        else:
            s = p.pct_change() * 100 if meta["change"] == "pct" else p.diff()
    elif meta["local"]:
        s = _local(meta["local"])
    else:
        t = _table()
        t = t[t["key"] == key]
        s = pd.Series(t["value"].to_numpy(float), index=pd.DatetimeIndex(t["d"]))
        if key in VALID_FROM:
            s = s[s.index >= pd.Timestamp(VALID_FROM[key])]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index.name = "d"
    return s.replace([np.inf, -np.inf], np.nan).dropna()


def yoy(s: pd.Series) -> pd.Series:
    """% change over the observation dated exactly 12 months earlier (monthly series dated the 1st); NaN if missing."""
    s = s[~s.index.duplicated(keep="last")].sort_index()
    before = s.reindex(pd.DatetimeIndex(s.index) - pd.DateOffset(months=12)).to_numpy(float)
    return pd.Series((s.to_numpy(float) / before - 1) * 100, index=s.index)


def available_dates(dates: pd.DatetimeIndex, timing: str) -> pd.DatetimeIndex:
    """First calendar date on which an observation dated `dates` may be used by an Indian session (see docstring)."""
    d = pd.DatetimeIndex(dates).normalize()
    if timing in ("asia_same_day", "india_same_day", "fx_reference"):
        return d
    if timing in ("us_prev_day", "india_next_day"):
        return d + pd.Timedelta(days=1)
    if timing == "us_late_release":
        return d + pd.offsets.BDay(1) + pd.Timedelta(days=1)
    if timing == "weekly_release":
        monday = d - pd.to_timedelta(d.day_of_week, unit="D")
        return monday + pd.Timedelta(days=9)  # Wednesday of the next week
    if timing == "monthly_release":
        return d.to_period("M").to_timestamp() + pd.DateOffset(months=2)
    if timing == "monthly_release_late":
        return d.to_period("M").to_timestamp() + pd.DateOffset(months=3)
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
