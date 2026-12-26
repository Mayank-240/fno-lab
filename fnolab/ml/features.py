"""Point-in-time feature table for NIFTY: one row per regular session, built ONLY from what was known strictly
before the 09:20 IST entry on that session.

Two knowledge classes (FEATURES[i]["known"]):
  prev_close   computable from data dated on or before the PREVIOUS exchange session p(d) (its close at 15:30 IST).
  entry        additionally uses bars of session d stamped 09:15-09:19.

Bar timestamps (verified, see `_entry_window`): the minute cache stamps each bar with its START minute. A regular
session runs 09:15 ... 15:29 (375 bars, no 15:29 -> 15:30 bar is missing), and the backtest engine's own frozen trade
(tests/test_engine.py) reads "spot 09:19 close -> ATM, CE 09:20 open": the 09:19 bar closes at 09:20 and an order
placed on it fills at the 09:20 bar's open. So "known at a 09:20 entry" = bars with 09:15 <= ts < 09:20.
Some sessions (Feb 2025) also carry 09:07-09:14 pre-open and 15:30-16:00 post-close bars; they are clipped away
before anything is computed, so the overnight gap never leaks into an intraday return.

Previous session: p(d) = the latest exchange session strictly before d, from the union of the daily index file's
Nifty 50 dates and the minute sessions. It is NOT a shift on the minute calendar: 2025-05-08 is a real session with
no minute data, so for 2025-05-09 the minute-derived prev_close features are NaN rather than silently a day stale.
Daily F&O and VIX values are taken from p(d) exactly (NaN when that day is missing).

Nearest expiry: the earliest NIFTY option expiry >= d listed in the exchange's daily F&O file on the latest file
date before d (the minute cache has holes, and day d's own file is published after its close), or an earlier expiry
>= d that traded in d's 09:15-09:19 option bars (holiday-moved expiries, a newly listed first weekly). Days to expiry are
WEEKDAYS from d to the expiry (np.busday_count, exchange holidays not removed): counting sessions from the data
would use the future. If the entry straddle for that expiry did not trade by 09:19 it is NaN; the next expiry is
never substituted.

Macro columns use fnolab.data.macro's timing classes evaluated at p(d), i.e. what was public by the PREVIOUS Indian
close, as fnolab.ml's design asks. That is conservative for US-close series: the US close of calendar day d-1
(01:30/02:30 IST on d) is also public before 09:20 on d but is not used here.

Rows: every session from `start` to `end` that has a 09:15 spot bar (Muhurat and other evening sessions are
skipped, as the engine skips them). Whether a row exists depends only on pre-09:20 data.
"""
from __future__ import annotations

import time
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from fnolab import config, ml
from fnolab.analysis import prices, stock
from fnolab.data import macro, minute
from fnolab.options import bs

FEATURES: list[dict] = [
    # minute spot, previous session
    {"key": "f_rv_1d", "label": "Realised vol, previous session", "known": "prev_close",
     "describe": "Annualised volatility (%) from the previous session's 1-minute log returns, scaled to a full 375-minute session."},
    {"key": "f_rv_5d", "label": "Realised vol, last 5 sessions", "known": "prev_close",
     "describe": "Square root of the mean daily realised variance over the last 5 sessions up to the previous close, annualised %."},
    {"key": "f_rv_22d", "label": "Realised vol, last 22 sessions", "known": "prev_close",
     "describe": "Square root of the mean daily realised variance over the last 22 sessions up to the previous close, annualised %."},
    {"key": "f_range_1d", "label": "Previous session's range", "known": "prev_close",
     "describe": "Previous session's high minus low as % of its close (1-minute spot, 09:15-15:29)."},
    {"key": "f_ret_1d", "label": "Previous session's return", "known": "prev_close",
     "describe": "Close-to-close % return of the previous session (last 1-minute prints)."},
    {"key": "f_ret_5d", "label": "5-session return", "known": "prev_close",
     "describe": "% return over the 5 sessions ending at the previous close."},
    {"key": "f_ret_20d", "label": "20-session return", "known": "prev_close",
     "describe": "% return over the 20 sessions ending at the previous close."},
    # daily files, previous session
    {"key": "f_vix", "label": "India VIX", "known": "prev_close",
     "describe": "India VIX close of the previous session."},
    {"key": "f_vix_chg", "label": "India VIX 1-day change", "known": "prev_close",
     "describe": "% change of India VIX on the previous session."},
    {"key": "f_vrp", "label": "VIX minus realised vol", "known": "prev_close",
     "describe": "India VIX minus 22-session realised vol (vol points): a variance-risk-premium proxy."},
    {"key": "f_atm_iv", "label": "ATM implied vol (daily file)", "known": "prev_close",
     "describe": "At-the-money implied vol (%) of the nearest expiry with 5+ days left, from the previous session's settlement prices."},
    {"key": "f_fut_oi_chg", "label": "Futures OI change", "known": "prev_close",
     "describe": "% change in total NIFTY futures open interest on the previous session."},
    {"key": "f_pcr", "label": "Put/call OI ratio", "known": "prev_close",
     "describe": "Total NIFTY put open interest over call open interest at the previous close (all expiries)."},
    # macro, as known at the previous Indian close
    {"key": "f_spx_chg", "label": "S&P 500 latest move", "known": "prev_close",
     "describe": "% change of the S&P 500 in its latest session known at the previous Indian close."},
    {"key": "f_us_vix", "label": "US VIX", "known": "prev_close",
     "describe": "US VIX close, latest known at the previous Indian close."},
    {"key": "f_brent_chg", "label": "Brent crude latest move", "known": "prev_close",
     "describe": "% change of Brent spot over its own previous observation, latest known at the previous Indian close."},
    {"key": "f_usdinr_chg", "label": "USD/INR 1-day move", "known": "prev_close",
     "describe": "% change of the rupee rate implied by NSE's Nifty50 USD index on the previous session (+ = rupee weaker)."},
    {"key": "f_us10y_chg", "label": "US 10-year yield move", "known": "prev_close",
     "describe": "Change in basis points of the US 10-year Treasury yield, latest known at the previous Indian close."},
    # entry: bars 09:15-09:19 of the session
    {"key": "f_gap", "label": "Overnight gap", "known": "entry",
     "describe": "Open of the 09:15 bar vs the previous session's last print, %."},
    {"key": "f_or5_range", "label": "First five minutes' range", "known": "entry",
     "describe": "High minus low of the 09:15-09:19 bars as % of the 09:15 open."},
    {"key": "f_or5_ret", "label": "First five minutes' return", "known": "entry",
     "describe": "09:19 bar close vs 09:15 bar open, %."},
    {"key": "f_straddle_pct", "label": "ATM straddle as % of spot", "known": "entry",
     "describe": "Nearest-expiry ATM call + put (last closes at or before the 09:19 bar) as % of the 09:19 spot: the market's implied move to expiry."},
    {"key": "f_straddle_iv", "label": "Straddle implied vol", "known": "entry",
     "describe": "Mean Black-76 implied vol (%) of the two ATM legs at entry, forward from put-call parity, time to expiry 15:30."},
    {"key": "f_dte", "label": "Days to expiry", "known": "entry",
     "describe": "Weekdays from the session to the nearest expiry (0 on expiry day; exchange holidays not removed)."},
    {"key": "f_weekday", "label": "Weekday", "known": "entry",
     "describe": "Day of week of the session (0 = Monday)."},
    {"key": "f_is_expiry", "label": "Expiry day", "known": "entry",
     "describe": "1 when the nearest NIFTY option expiry is this session, else 0."},
]
KEYS = [f["key"] for f in FEATURES]

OPEN_MIN, CLOSE_MIN = 9 * 60 + 15, 15 * 60 + 29   # bars stamped by their START minute
ENTRY_MIN = int(ml.ENTRY_TIME[:2]) * 60 + int(ml.ENTRY_TIME[3:])   # 09:20: bars stamped before it are known
SESSION_BARS = 375
LOOKBACK_DAYS = 70          # calendar days of history loaded before `start` (covers the 22- and 20-session windows)
FO_EXPIRY_STALE = 7         # days a daily F&O expiry listing may be old
MAX_ATM_DISTANCE = 100      # points between spot and the straddle strike before it is not "ATM"


def path(name: str = ml.UNDERLYING):
    return ml.ML_DIR / f"features_{name}.parquet"


# ---------------------------------------------------------------- loaders (thin; truncated/patched in tests)


def load_inputs(start: date, end: date | None, name: str = ml.UNDERLYING) -> dict:
    """Everything `compute` needs. Each loader returns raw, dated data; no feature logic here."""
    lo = pd.Timestamp(start) - pd.Timedelta(days=LOOKBACK_DAYS)
    hi = pd.Timestamp(end) + pd.Timedelta(days=1) if end is not None else None
    sp = minute.spot_frame(name).reset_index()
    sp = sp[(sp["ts"] >= lo) & ((sp["ts"] < hi) if hi is not None else True)]
    con = duckdb.connect()
    where = f"d >= DATE '{pd.Timestamp(start).date()}'" + (f" AND d <= DATE '{pd.Timestamp(end).date()}'" if end else "")
    opts = con.execute(f"""
        SELECT ts, expiry::DATE expiry, strike, cp, c
        FROM read_parquet('{config.MINUTE_DIR}/{name}_OPTION/*/*.parquet', hive_partitioning=true)
        WHERE {where} AND hour(ts) * 60 + minute(ts) >= {OPEN_MIN} AND hour(ts) * 60 + minute(ts) < {ENTRY_MIN}""").df()
    exp = con.execute(f"""
        SELECT DISTINCT d::DATE d, expiry::DATE expiry FROM read_parquet('{config.EOD_DIR}/fo/*.parquet')
        WHERE symbol = ? AND kind = 'IDO' AND expiry >= d""", [name]).df()
    idx = prices.index_history("Nifty 50" if name == "NIFTY" else name)
    fo = stock.fo_history(name)[["d", "fut_oi", "pcr", "atm_iv"]].copy()
    mac = {k: macro.raw(k) for k in ("india_vix", "sp500", "us_vix", "brent", "usdinr", "us10y")}
    return {"spot": sp[["ts", "o", "h", "l", "c"]].reset_index(drop=True), "opts": opts, "expiries": exp,
            "calendar": pd.DatetimeIndex(pd.to_datetime(idx["d"])), "fo": fo, "macro": mac}


def truncate(inputs: dict, d) -> dict:
    """Inputs as they stood just before 09:20 on session d: minute bars before d 09:20, daily rows dated before d,
    macro observations dated before d. Used by the leakage tests."""
    d = pd.Timestamp(d).normalize()
    cut = d + pd.Timedelta(minutes=ENTRY_MIN)
    return {
        "spot": inputs["spot"][inputs["spot"]["ts"] < cut],
        "opts": inputs["opts"][inputs["opts"]["ts"] < cut],
        "expiries": inputs["expiries"][pd.to_datetime(inputs["expiries"]["d"]) < d],
        "calendar": inputs["calendar"][inputs["calendar"] < d],
        "fo": inputs["fo"][pd.to_datetime(inputs["fo"]["d"]) < d],
        "macro": {k: s[s.index < d] for k, s in inputs["macro"].items()},
    }


# ---------------------------------------------------------------- pure pieces


def clip_regular(spot: pd.DataFrame) -> pd.DataFrame:
    """Bars of the regular session only (09:15-15:29 by start minute), sessions that opened at 09:15."""
    m = spot["ts"].dt.hour * 60 + spot["ts"].dt.minute
    s = spot[(m >= OPEN_MIN) & (m <= CLOSE_MIN)].sort_values("ts").copy()
    s["d"] = s["ts"].dt.normalize()
    first = s.groupby("d")["ts"].transform("min")
    return s[(first.dt.hour * 60 + first.dt.minute) == OPEN_MIN].reset_index(drop=True)


def daily_rv(spot: pd.DataFrame, min_returns: int = 30) -> pd.DataFrame:
    """Per session (index d): o, h, l, c, n bars, var = annualised realised variance.

    var = mean of squared 1-minute log returns of closes inside the session x 375 x 252: the sum of squared returns
    for a full session, scaled up for short sessions (Saturday specials, the 2021-02-24 outage). Overnight returns
    are excluded. NaN when fewer than `min_returns` returns."""
    s = spot.sort_values("ts")
    if "d" not in s:
        s = s.assign(d=s["ts"].dt.normalize())
    lc = np.log(s["c"].to_numpy(float))
    r = np.diff(lc, prepend=np.nan)
    r[np.r_[True, s["d"].to_numpy()[1:] != s["d"].to_numpy()[:-1]]] = np.nan   # first bar of each day
    s = s.assign(r2=r * r)
    g = s.groupby("d")
    out = pd.DataFrame({"o": g["o"].first(), "h": g["h"].max(), "l": g["l"].min(), "c": g["c"].last(),
                        "n": g["c"].size(), "nret": g["r2"].count(), "ms": g["r2"].mean()})
    out["var"] = (out["ms"] * SESSION_BARS * 252).where(out["nret"] >= min_returns)
    return out.drop(columns=["ms", "nret"])


def har(var: pd.Series) -> pd.DataFrame:
    """Log-HAR inputs on a session-indexed variance series (NaN = missing session): annualised vol in % over 1, 5
    and 22 sessions, each ending at that session. The 5/22 windows need 4/18 non-missing sessions."""
    return pd.DataFrame({"rv_1d": np.sqrt(var) * 100,
                         "rv_5d": np.sqrt(var.rolling(5, min_periods=4).mean()) * 100,
                         "rv_22d": np.sqrt(var.rolling(22, min_periods=18).mean()) * 100}, index=var.index)


def prev_session(days: pd.DatetimeIndex, calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """For each day, the latest calendar session strictly before it (NaT if none)."""
    cal = np.sort(pd.DatetimeIndex(calendar).normalize().unique().values)
    k = np.searchsorted(cal, pd.DatetimeIndex(days).normalize().values, side="left") - 1
    out = np.where(k >= 0, cal[np.maximum(k, 0)], np.datetime64("NaT", "ns"))
    return pd.DatetimeIndex(out)


def _at(frame: pd.DataFrame, when: pd.DatetimeIndex) -> pd.DataFrame:
    """Rows of a date-indexed frame at exactly these dates (NaN where missing)."""
    return frame.reindex(when).set_axis(range(len(when)))


def _entry_window(opts: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Last close at or before the 09:19 bar for each (d, expiry, strike, cp) on the rows' sessions."""
    o = opts.copy()
    o["d"] = o["ts"].dt.normalize()
    m = o["ts"].dt.hour * 60 + o["ts"].dt.minute
    o = o[(m >= OPEN_MIN) & (m < ENTRY_MIN)]
    o = o.sort_values("ts").groupby(["d", "expiry", "strike", "cp"], as_index=False)["c"].last()
    o["expiry"] = pd.to_datetime(o["expiry"])
    return o


def _straddles(rows: pd.DataFrame, opts: pd.DataFrame) -> pd.DataFrame:
    """ATM straddle on each row's expiry: strike nearest the 09:19 spot among strikes where both legs traded."""
    last = _entry_window(opts, rows)
    want = rows[["d", "expiry", "spot"]].dropna()
    last = last.merge(want, on=["d", "expiry"])
    wide = last.pivot_table(index=["d", "expiry", "strike", "spot"], columns="cp", values="c").reset_index()
    if wide.empty or not {"CE", "PE"} <= set(wide.columns):
        return pd.DataFrame({"d": pd.Series(dtype="datetime64[ns]"), **{k: pd.Series(dtype=float) for k in ("strike", "CE", "PE")}})
    wide = wide.dropna(subset=["CE", "PE"])
    wide["dist"] = (wide["strike"] - wide["spot"]).abs()
    wide = wide.sort_values(["d", "dist", "strike"]).drop_duplicates("d")
    wide = wide[wide["dist"] <= MAX_ATM_DISTANCE]
    return wide[["d", "strike", "CE", "PE"]]


def _nearest_expiry(days: pd.Series, expiries: pd.DataFrame) -> pd.Series:
    """Earliest listed expiry >= d, from the latest daily F&O listing dated before d (within FO_EXPIRY_STALE days)."""
    ex = expiries.assign(d=pd.to_datetime(expiries["d"]), expiry=pd.to_datetime(expiries["expiry"]))
    listing = np.sort(ex["d"].unique())
    by = {k: np.sort(g["expiry"].values) for k, g in ex.groupby("d")}
    out = []
    for d in pd.to_datetime(days):
        k = np.searchsorted(listing, np.datetime64(d), side="left") - 1
        if k < 0 or (d - pd.Timestamp(listing[k])).days > FO_EXPIRY_STALE:
            out.append(pd.NaT)
            continue
        es = by[listing[k]]
        es = es[es >= np.datetime64(d)]
        out.append(pd.Timestamp(es[0]) if len(es) else pd.NaT)
    return pd.Series(pd.DatetimeIndex(out), index=days.index)


def _macro(raw: dict, when: pd.DatetimeIndex) -> pd.DataFrame:
    """Macro values as public by the close of the sessions `when` (fnolab.data.macro timing classes)."""
    def al(s, key):
        meta = macro.COLUMNS[key]
        return macro.align_series(s, when, meta["timing"], meta["frequency"], meta["stale_days"])

    def pct(s):
        return (s.pct_change() * 100).dropna()

    v = raw["india_vix"]
    return pd.DataFrame({
        "f_vix": al(v, "india_vix"), "f_vix_chg": al(pct(v), "india_vix"),
        "f_spx_chg": al(pct(raw["sp500"]), "sp500"), "f_us_vix": al(raw["us_vix"], "us_vix"),
        "f_brent_chg": al(pct(raw["brent"]), "brent"), "f_usdinr_chg": al(pct(raw["usdinr"]), "usdinr"),
        "f_us10y_chg": al((raw["us10y"].diff() * 100).dropna(), "us10y"),
    })


def compute(inputs: dict, start=None, end=None) -> pd.DataFrame:
    """The feature table from loaded inputs. Pure: reads nothing, writes nothing."""
    sp = clip_regular(inputs["spot"])
    days = pd.DatetimeIndex(sp["d"].unique()).sort_values()
    if start is not None:
        days = days[days >= pd.Timestamp(start)]
    if end is not None:
        days = days[days <= pd.Timestamp(end)]
    rows = pd.DataFrame({"d": days})
    rows["asof"] = rows["d"] + pd.Timedelta(minutes=ENTRY_MIN)
    cal = pd.DatetimeIndex(inputs["calendar"]).normalize().union(pd.DatetimeIndex(sp["d"].unique())).sort_values()
    p = prev_session(days, cal)
    # minute features skip special sessions that did not open at 09:15 (Muhurat): a one-hour evening session is
    # not a "previous day" for realised vol or returns. A regular session with no minute data stays a NaN gap.
    raw_days = inputs["spot"]["ts"].dt.normalize()
    special = pd.DatetimeIndex(raw_days.unique()).difference(pd.DatetimeIndex(sp["d"].unique()))
    reg = cal.difference(special)
    p_reg = prev_session(days, reg)

    # previous-session features from the 1-minute spot series, on the exchange calendar (gaps stay NaN)
    dl = daily_rv(sp).reindex(reg)
    h = har(dl["var"])
    c = dl["c"]
    prevf = pd.DataFrame({
        "f_rv_1d": h["rv_1d"], "f_rv_5d": h["rv_5d"], "f_rv_22d": h["rv_22d"],
        "f_range_1d": (dl["h"] - dl["l"]) / dl["c"] * 100,
        "f_ret_1d": (c / c.shift(1) - 1) * 100, "f_ret_5d": (c / c.shift(5) - 1) * 100,
        "f_ret_20d": (c / c.shift(20) - 1) * 100, "prev_c": c}, index=reg)
    rows = pd.concat([rows, _at(prevf, p_reg)], axis=1)

    # daily F&O and macro at the previous session
    fo = inputs["fo"].assign(d=pd.to_datetime(inputs["fo"]["d"])).drop_duplicates("d").set_index("d").sort_index()
    fo["f_fut_oi_chg"] = (fo["fut_oi"] / fo["fut_oi"].shift(1) - 1) * 100
    fo = fo.rename(columns={"pcr": "f_pcr", "atm_iv": "f_atm_iv"})[["f_atm_iv", "f_fut_oi_chg", "f_pcr"]]
    rows = pd.concat([rows, _at(fo, p), _macro(inputs["macro"], p).set_axis(range(len(rows)))], axis=1)
    rows["f_vrp"] = rows["f_vix"] - rows["f_rv_22d"]

    # entry window: bars stamped 09:15..09:19 of d
    win = sp[sp["ts"] < sp["d"] + pd.Timedelta(minutes=ENTRY_MIN)]
    g = win.groupby("d")
    e = pd.DataFrame({"o": g["o"].first(), "h": g["h"].max(), "l": g["l"].min(), "spot": g["c"].last()})
    e = _at(e, days)
    rows["spot"] = e["spot"]
    rows["f_gap"] = (e["o"] / rows["prev_c"] - 1) * 100
    rows["f_or5_range"] = (e["h"] - e["l"]) / e["o"] * 100
    rows["f_or5_ret"] = (e["spot"] / e["o"] - 1) * 100

    # nearest expiry: the previous daily listing, or an earlier one seen trading in d's 09:15-09:19 bars (an expiry
    # moved for a holiday, e.g. 2023-06-29 -> 06-28; the first weekly, listed on 2019-02-11 itself)
    listed = _nearest_expiry(rows["d"], inputs["expiries"])
    seen = _entry_window(inputs["opts"], rows)
    seen = seen[seen["expiry"] >= seen["d"]].groupby("d")["expiry"].min()
    seen = pd.Series(pd.DatetimeIndex(seen.reindex(pd.DatetimeIndex(rows["d"])).to_numpy()), index=rows.index).astype("datetime64[ns]")
    listed = pd.to_datetime(listed).astype("datetime64[ns]")
    rows["expiry"] = listed.where(listed.notna() & ~(seen < listed), seen)
    ok = rows["expiry"].notna()
    rows["f_dte"] = np.nan
    rows.loc[ok, "f_dte"] = np.busday_count(rows.loc[ok, "d"].values.astype("datetime64[D]"),
                                            rows.loc[ok, "expiry"].values.astype("datetime64[D]")).astype(float)
    rows["f_is_expiry"] = (rows["f_dte"] == 0).astype(float).where(ok)
    rows["f_weekday"] = rows["d"].dt.day_of_week.astype(float)

    st = _straddles(rows, inputs["opts"])
    rows = rows.merge(st, on="d", how="left")
    K, C, P, S = (rows[k].to_numpy(float) for k in ("strike", "CE", "PE", "spot"))
    rows["f_straddle_pct"] = (C + P) / S * 100
    T = ((rows["expiry"] + pd.Timedelta(hours=15, minutes=30)) - rows["asof"]).dt.total_seconds().to_numpy(float) / (365 * 86400)
    F = K + C - P
    with np.errstate(invalid="ignore", divide="ignore"):
        has = np.isfinite(C + P + T) & (T > 0)
        iv = np.full((2, len(rows)), np.nan)
        if has.any():
            iv[0, has] = bs.implied_vol(C[has], F[has], K[has], T[has], True)
            iv[1, has] = bs.implied_vol(P[has], F[has], K[has], T[has], False)
        n = np.isfinite(iv).sum(axis=0)
        rows["f_straddle_iv"] = np.where(n > 0, np.nansum(iv, axis=0) / np.maximum(n, 1), np.nan) * 100

    out = rows[["d", "asof"] + KEYS].copy()
    out[KEYS] = out[KEYS].astype(float)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- public


def build(start=ml.DEV_START, end=None, log=print) -> pd.DataFrame:
    """Compute the table from `start` to `end` (None = latest session with minute data) and write it to data/ml."""
    t0 = time.time()
    inputs = load_inputs(start, end)
    out = compute(inputs, start, end)
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path(), index=False)
    if len(out):
        log(f"features {ml.UNDERLYING}: {len(out)} sessions {out['d'].min().date()} to {out['d'].max().date()}, "
            f"{len(KEYS)} features, {time.time() - t0:.1f}s")
    return out


def table() -> pd.DataFrame:
    return pd.read_parquet(path()) if path().exists() else build(log=lambda m: None)


def feature_row(d) -> pd.Series:
    """The row for session d. A date after the last session in the table (the next session, before its minute data
    exists) is computed on the fly: its prev_close features are filled, its entry features NaN."""
    d = pd.Timestamp(d).normalize()
    t = table()
    hit = t[t["d"] == d]
    if len(hit):
        return hit.iloc[0]
    if len(t) and d <= t["d"].max():
        raise KeyError(f"{d.date()} is not a regular session in the feature table")
    inputs = load_inputs((d - pd.Timedelta(days=1)).date(), None)
    sp = inputs["spot"]
    stub = pd.DataFrame({"ts": [d + pd.Timedelta(minutes=OPEN_MIN)], "o": [np.nan], "h": [np.nan], "l": [np.nan], "c": [np.nan]})
    inputs["spot"] = pd.concat([sp[sp["ts"] < d], stub], ignore_index=True)
    row = compute(inputs, d, d)
    return row.iloc[0]
