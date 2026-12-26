"""Inputs for predicting the SIZE of the option premium (implied against expected volatility), known at the
previous close.

Built as inputs only. No trade in the registry survived the second round, and at one lot "sizing" is just take or
skip, so no P&L rule is attached to these and no trial is spent. They are here so that a future, pre-declared test
has point-in-time data to use.

Per session d, all from the exchange's daily F&O file dated the PREVIOUS session:
    v_iv_near    at-the-money implied volatility (%, annualised) of the first expiry with at least NEAR_MIN_DAYS
                 calendar days left; the mean of the call's and the put's, forward from put-call parity
    v_iv_far     the same for the first expiry with at least FAR_MIN_DAYS calendar days left
    v_slope      v_iv_far - v_iv_near (positive: longer-dated options are priced richer)
    v_days_near  calendar days to the near expiry
    v_premium    log(v_iv_near / forecast), where forecast is the walk-forward Log-HAR forecast of session d's
                 realised volatility. The forecast covers trading hours only, so the level is not a fair "implied
                 minus realised"; its movement over time is the usable part.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from fnolab import config, ml
from fnolab.options import bs

NEAR_MIN_DAYS, FAR_MIN_DAYS = 2, 21     # skip the last day's pin noise; "far" is about a month out
COLUMNS = ["v_iv_near", "v_iv_far", "v_slope", "v_days_near", "v_premium"]


def _atm_rows(start: str = "2018-01-01") -> pd.DataFrame:
    """One row per (day, expiry): the traded call and put closes at the strike nearest the index close."""
    q = f"""
      with o as (select d, expiry, strike, cp, c, underlying from read_parquet('{config.EOD_DIR}/fo/*.parquet')
                 where symbol = '{ml.UNDERLYING}' and kind = 'IDO' and volume > 0 and c > 0 and d >= '{start}' and underlying > 0),
           p as (select d, expiry, strike, max(underlying) u, max(case when cp='CE' then c end) ce, max(case when cp='PE' then c end) pe
                 from o group by 1, 2, 3 having ce is not null and pe is not null)
      select d, expiry, strike, u, ce, pe from p
      qualify row_number() over (partition by d, expiry order by abs(strike - u), strike) = 1 order by d, expiry"""
    return duckdb.sql(q).df()


def daily_iv(rows: pd.DataFrame) -> pd.DataFrame:
    """Per daily-file date: near and far at-the-money implied volatility. Pure."""
    r = rows.copy()
    r["days"] = (pd.to_datetime(r["expiry"]) - pd.to_datetime(r["d"])).dt.days
    r = r[r["days"] >= NEAR_MIN_DAYS]
    F = r["strike"] + r["ce"] - r["pe"]
    T = r["days"].to_numpy(float) / 365.0
    k = r["strike"].to_numpy(float)
    ivc = bs.implied_vol(r["ce"].to_numpy(float), F.to_numpy(float), k, T, True)
    ivp = bs.implied_vol(r["pe"].to_numpy(float), F.to_numpy(float), k, T, False)
    r["iv"] = np.nanmean(np.vstack([ivc, ivp]), axis=0) * 100
    r = r[np.isfinite(r["iv"]) & (r["iv"] > 0)]
    near = r.sort_values(["d", "days"]).groupby("d").first()[["iv", "days"]]
    far = r[r["days"] >= FAR_MIN_DAYS].sort_values(["d", "days"]).groupby("d").first()["iv"]
    out = pd.DataFrame({"v_iv_near": near["iv"], "v_days_near": near["days"].astype(float), "v_iv_far": far})
    out["v_slope"] = out["v_iv_far"] - out["v_iv_near"]
    return out


def compute(rows: pd.DataFrame, sessions: pd.DatetimeIndex, forecast: pd.Series) -> pd.DataFrame:
    """Row for session d = the daily file of the latest date strictly before d, plus that session's forecast."""
    iv = daily_iv(rows)
    iv.index = pd.to_datetime(iv.index)
    s = pd.DatetimeIndex(sessions)
    pos = np.searchsorted(iv.index.values, s.values, side="left") - 1
    ok = pos >= 0
    out = pd.DataFrame(np.nan, index=s, columns=[c for c in COLUMNS if c != "v_premium"])
    out.loc[ok, :] = iv.iloc[pos[ok]][out.columns].to_numpy()
    stale = np.full(len(s), np.inf)                                          # a gap of over a week means no usable file
    stale[ok] = (s.values[ok] - iv.index.values[pos[ok]]) / np.timedelta64(1, "D")
    out[stale > 7] = np.nan
    fc = forecast.reindex(s)
    out["v_premium"] = np.log(out["v_iv_near"] / fc.where(fc > 0))
    return out[COLUMNS]


def build(log=print) -> pd.DataFrame:
    from fnolab.ml import features, models, pipeline

    sessions = pd.DatetimeIndex(features.table().sort_values("d")["d"])
    fc = models.walk_forward_forecast(pipeline.realised_series())
    out = compute(_atm_rows(), sessions, fc).reset_index(names="d")
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(ml.ML_DIR / "vrp_NIFTY.parquet", index=False)
    log(f"premium inputs: {len(out)} sessions through {out['d'].iloc[-1].date()}")
    return out


def table() -> pd.DataFrame:
    p = ml.ML_DIR / "vrp_NIFTY.parquet"
    return pd.read_parquet(p) if p.exists() else build(log=lambda m: None)
