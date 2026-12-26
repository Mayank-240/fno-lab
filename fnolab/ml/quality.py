"""Which sessions' minute option data can be trusted for labels.

The minute archive has holes (contracts that expired before they were fetched). On such a day the engine's
"weekly" rule quietly trades the next expiry instead, which is a different strategy. The exchange's daily F&O file
is complete, so it is the reference: a session is good when the minute cache holds the same nearest expiry and
covers nearly all of that expiry's traded volume.
"""
from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

from fnolab import config, ml

MIN_COVERAGE = 0.98   # share of the nearest expiry's traded volume (daily file) whose contracts are in the minute cache


def path(name: str = ml.UNDERLYING):
    return ml.ML_DIR / f"day_quality_{name}.parquet"


def build(name: str = ml.UNDERLYING, log=print) -> pd.DataFrame:
    """One row per session from 2018: d, nearest_eod, nearest_min, coverage, ok, reason. Written to data/ml."""
    con = duckdb.connect()
    fo = f"read_parquet('{config.EOD_DIR}/fo/*.parquet')"
    mn = f"read_parquet('{config.MINUTE_DIR}/{name}_OPTION/*/*.parquet', hive_partitioning=true)"
    eod = con.execute(f"""
        WITH o AS (SELECT d::DATE d, expiry::DATE e, strike::INT strike, cp, volume FROM {fo}
                   WHERE symbol = ? AND kind = 'IDO' AND expiry >= d AND d >= DATE '2018-01-01'),
             n AS (SELECT d, min(e) e FROM o GROUP BY d)
        SELECT o.d, o.e nearest_eod, o.strike, o.cp, o.volume FROM o JOIN n ON o.d = n.d AND o.e = n.e""", [name]).df()
    have = con.execute(f"SELECT DISTINCT d, expiry e, strike, cp FROM {mn}").df()
    near_min = have[have["e"] >= have["d"]].groupby("d")["e"].min().rename("nearest_min")
    have["have"] = True
    m = eod.merge(have, left_on=["d", "nearest_eod", "strike", "cp"], right_on=["d", "e", "strike", "cp"], how="left")
    m["got"] = m["volume"].where(m["have"].eq(True), 0)
    g = m.groupby("d").agg(nearest_eod=("nearest_eod", "first"), vol=("volume", "sum"), got=("got", "sum"))
    out = g.join(near_min, how="outer")
    out["coverage"] = (out["got"] / out["vol"]).where(out["vol"] > 0)
    reason = pd.Series("", index=out.index)
    reason[out["nearest_eod"].isna()] = "no row in the exchange's daily file"
    reason[out["nearest_min"].isna()] = "no minute option data"
    both = out["nearest_eod"].notna() & out["nearest_min"].notna()
    reason[both & (pd.to_datetime(out["nearest_eod"]) != pd.to_datetime(out["nearest_min"]))] = "nearest expiry missing from the minute data"
    reason[(reason == "") & (out["coverage"].fillna(0) < MIN_COVERAGE)] = "traded contracts missing from the minute data"
    out["reason"] = reason
    out["ok"] = reason == ""
    out = out.drop(columns=["vol", "got"]).reset_index().rename(columns={"index": "d"})
    out["d"] = pd.to_datetime(out["d"])
    out = out.sort_values("d").reset_index(drop=True)
    ml.ML_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path(name), index=False)
    log(f"day quality {name}: {int(out['ok'].sum())} of {len(out)} sessions usable; "
        f"excluded by reason: {out[~out['ok']]['reason'].value_counts().to_dict()}")
    return out


def table(name: str = ml.UNDERLYING) -> pd.DataFrame:
    return pd.read_parquet(path(name)) if path(name).exists() else build(name, log=lambda m: None)


def good_days(start: date, end: date, name: str = ml.UNDERLYING) -> set[date]:
    t = table(name)
    t = t[t["ok"] & (t["d"] >= pd.Timestamp(start)) & (t["d"] <= pd.Timestamp(end))]
    return {x.date() for x in t["d"]}
