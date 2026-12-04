"""Per-day cache of the minute archive, and fast day loaders for the backtester.

The archive (one parquet per year, sorted by time) is read-only. We rewrite it as
one file per trading day, sorted by contract, so a backtest reads ~2 MB per day
instead of scanning a 500 MB year file.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.dataset as pads
import pyarrow.parquet as pq

from fnolab import config


def _archive_files(dataset: str) -> list[Path]:
    return sorted((config.ARCHIVE_DIR / "PROCESSED_YEAR_WISE" / dataset).glob("*.parquet"))


def _manifest_path() -> Path:
    return config.MINUTE_DIR / "manifest.json"


def load_manifest() -> dict:
    p = _manifest_path()
    return json.loads(p.read_text()) if p.exists() else {}


def build_cache(names: list[str] | None = None, force: bool = False, log=print) -> None:
    """(Re)build the per-day cache for any archive year file that changed since last build."""
    names = names or list(config.UNDERLYINGS)
    config.MINUTE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    con = duckdb.connect()
    con.execute("SET memory_limit='12GB'")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{config.DATA_DIR / 'tmp'}'")
    for name in names:
        for kind in ("OPTION", "FUTURE"):
            ds = f"{name}_{kind}"
            out = config.MINUTE_DIR / ds
            for f in _archive_files(ds):
                stamp = f"{f.stat().st_mtime_ns}:{f.stat().st_size}"
                if not force and manifest.get(str(f)) == stamp:
                    continue
                year = f.stem[-4:]
                log(f"caching {ds} {year} ...")
                # drop this year's old partitions so removed days do not linger
                for old in out.glob(f"d={year}-*"):
                    for x in old.glob("*"):
                        x.unlink()
                    old.rmdir()
                strike = 'CAST(StrikePrice AS INTEGER) AS strike, "CE/PE" AS cp,' if kind == "OPTION" else ""
                order = "expiry, cp, strike, ts" if kind == "OPTION" else "expiry, ts"
                con.execute(f"""
                    COPY (
                      SELECT CAST(Datetime AS DATE) AS d, Datetime AS ts,
                             CAST(ExpiryDate AS DATE) AS expiry, {strike}
                             CAST(Open AS DOUBLE) AS o, CAST(High AS DOUBLE) AS h,
                             CAST(Low AS DOUBLE) AS l, CAST(Close AS DOUBLE) AS c,
                             Volume AS v, OpenInterest AS oi
                      FROM read_parquet('{f}')
                      ORDER BY d, {order}
                    ) TO '{out}' (FORMAT parquet, PARTITION_BY (d), OVERWRITE_OR_IGNORE, COMPRESSION zstd)
                """)
                manifest[str(f)] = stamp
                _manifest_path().write_text(json.dumps(manifest, indent=1))
        spot_csv = config.ARCHIVE_DIR / f"{name}_SPOT.csv"
        if spot_csv.exists():
            stamp = f"{spot_csv.stat().st_mtime_ns}:{spot_csv.stat().st_size}"
            if force or manifest.get(str(spot_csv)) != stamp:
                log(f"caching {name}_SPOT ...")
                con.execute(f"""
                    COPY (SELECT CAST("Date" AS TIMESTAMP) AS ts, Open AS o, High AS h, Low AS l, Close AS c
                          FROM read_csv('{spot_csv}', header=true) ORDER BY ts)
                    TO '{config.MINUTE_DIR / f"{name}_SPOT.parquet"}' (FORMAT parquet, COMPRESSION zstd)
                """)
                manifest[str(spot_csv)] = stamp
                _manifest_path().write_text(json.dumps(manifest, indent=1))
        elif config.UNDERLYINGS.get(name, {}).get("reference") == "future":
            src = _archive_files(f"{name}_FUTURE") + _archive_files(f"{name}_OPTION")
            stamp = "|".join(f"{f.stat().st_mtime_ns}:{f.stat().st_size}" for f in src)
            out = config.MINUTE_DIR / f"{name}_SPOT.parquet"
            if src and (force or manifest.get(f"reference:{name}") != stamp or not out.exists()):
                log(f"building {name} reference series from futures ...")
                build_reference_from_futures(name)
                manifest[f"reference:{name}"] = stamp
                _manifest_path().write_text(json.dumps(manifest, indent=1))
    for fn in (spot_frame, trading_days, monthly_expiries):
        fn.cache_clear()
    log("minute cache up to date")


def build_reference_from_futures(name: str) -> pd.DataFrame:
    """Write <NAME>_SPOT.parquet for an underlying that has no spot series (MCX).

    Each day uses ONE futures contract: the one the nearest option expiry settles into,
    i.e. the first future expiring on or after that option expiry (a crude option
    expiring on the 17th devolves into the future expiring on the 19th). Minutes in
    which that future did not trade carry its last price forward, so option bars in
    those minutes are not dropped. Also writes <NAME>_REFERENCE.parquet (day -> contract).
    """
    con = duckdb.connect()
    fut = con.execute(
        f"SELECT ts, expiry, o, h, l, c FROM read_parquet('{config.MINUTE_DIR}/{name}_FUTURE/*/*.parquet')").df()
    fut["d"] = fut["ts"].dt.normalize()
    fut["expiry"] = pd.to_datetime(fut["expiry"])
    opt_dir = config.MINUTE_DIR / f"{name}_OPTION"
    opt = con.execute(
        f"SELECT DISTINCT expiry FROM read_parquet('{opt_dir}/*/*.parquet')"
    ).df() if any(opt_dir.glob("d=*")) else pd.DataFrame({"expiry": []})
    opt["expiry"] = pd.to_datetime(opt["expiry"])
    # every option expiry ever seen, not just those with bars that day: the archive is
    # missing the last day or two of some contracts, and the contract still settles then
    opt_expiries = np.sort(opt["expiry"].unique())
    frames, chosen = [], []
    for d, g in fut.groupby("d", sort=True):
        live = sorted(e for e in g["expiry"].unique() if e >= d)
        if not live:
            continue
        k = int(np.searchsorted(opt_expiries, np.datetime64(d)))
        target = opt_expiries[k] if k < len(opt_expiries) else None
        pick = next((e for e in live if target is not None and e >= target), live[0])
        bars = g[g["expiry"] == pick].drop_duplicates("ts").set_index("ts").sort_index()[["o", "h", "l", "c"]]
        full = bars.reindex(pd.date_range(bars.index[0], bars.index[-1], freq="min"))
        full["c"] = full["c"].ffill()
        for col in ("o", "h", "l"):
            full[col] = full[col].fillna(full["c"])
        frames.append(full.rename_axis("ts").reset_index())
        chosen.append({"d": d, "expiry": pick})
    out = pd.concat(frames, ignore_index=True)
    out["ts"] = out["ts"].astype("datetime64[ns]")
    out.to_parquet(config.MINUTE_DIR / f"{name}_SPOT.parquet", index=False, compression="zstd")
    pd.DataFrame(chosen).to_parquet(config.MINUTE_DIR / f"{name}_REFERENCE.parquet", index=False)
    return out


# ---------------------------------------------------------------- loaders


@lru_cache(maxsize=8)
def spot_frame(name: str) -> pd.DataFrame:
    """Whole spot history, indexed by timestamp."""
    df = pd.read_parquet(config.MINUTE_DIR / f"{name}_SPOT.parquet")
    return df.set_index("ts").sort_index()


@lru_cache(maxsize=8)
def trading_days(name: str) -> list[date]:
    """Days for which both spot and option data exist."""
    opt_dir = config.MINUTE_DIR / f"{name}_OPTION"
    opt_days = {date.fromisoformat(p.name[2:]) for p in opt_dir.glob("d=*")}
    spot_days = set(pd.unique(spot_frame(name).index.date))
    return sorted(opt_days & spot_days)


@lru_cache(maxsize=8)
def monthly_expiries(name: str) -> list[date]:
    """Monthly expiries = the set of futures expiry dates seen in the archive."""
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT DISTINCT expiry FROM read_parquet('{config.MINUTE_DIR}/{name}_FUTURE/*/*.parquet') ORDER BY 1"
    ).fetchall()
    return [r[0] for r in rows]


@dataclass
class Series:
    """One contract on one day, aligned to the day's minute grid.

    o/h/l are NaN in minutes with no bar; c is forward-filled from the last bar
    (NaN before the first bar of the day). `traded` marks minutes that had a bar
    with volume, so fills on stale prices can be counted.
    """

    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    traded: np.ndarray
    oi: np.ndarray
    v: np.ndarray | None = None  # volume per bar (0 where no bar)


class DayData:
    """All minute data for one underlying on one day."""

    def __init__(self, name: str, day: date, max_expiry_days: int = 70):
        self.name, self.day = name, day
        sp = spot_frame(name)
        s = sp.loc[str(day)]
        self.grid = s.index.values  # minute timestamps of the session, from spot
        self.n = len(self.grid)
        self.spot = s["c"].to_numpy()
        self.spot_o, self.spot_h, self.spot_l = s["o"].to_numpy(), s["h"].to_numpy(), s["l"].to_numpy()
        self.minute_of_day = (s.index.hour * 60 + s.index.minute).to_numpy()
        self._max_expiry_days = max_expiry_days
        self._opt: dict[tuple[date, str], dict[int, Series]] | None = None
        self._raw: pd.DataFrame | None = None
        self._fut: dict[date, Series] | None = None
        self._ind: dict = {}

    # -- loading
    def _load(self) -> None:
        path = config.MINUTE_DIR / f"{self.name}_OPTION" / f"d={self.day}"
        horizon = self.day + pd.Timedelta(days=self._max_expiry_days)
        tbl = pads.dataset(path).to_table(
            columns=["ts", "expiry", "strike", "cp", "o", "h", "l", "c", "v", "oi"],
            filter=pads.field("expiry") <= horizon,
        )
        df = tbl.to_pandas()
        df["i"] = np.searchsorted(self.grid, df["ts"].to_numpy())
        ok = (df["i"] < self.n) & (self.grid[np.minimum(df["i"], self.n - 1)] == df["ts"].to_numpy())
        self._raw = df[ok]
        self._opt = {}

    def _series(self, g: pd.DataFrame) -> Series:
        n = self.n
        o, h, l, c = (np.full(n, np.nan) for _ in range(4))
        traded = np.zeros(n, dtype=bool)
        oi = np.zeros(n)
        i = g["i"].to_numpy()
        o[i], h[i], l[i], c[i] = g["o"].to_numpy(), g["h"].to_numpy(), g["l"].to_numpy(), g["c"].to_numpy()
        vol = np.zeros(n)
        vol[i] = g["v"].to_numpy()
        traded[i] = g["v"].to_numpy() > 0
        oi[i] = g["oi"].to_numpy()
        # forward fill close and oi
        idx = np.where(~np.isnan(c), np.arange(n), -1)
        np.maximum.accumulate(idx, out=idx)
        c = np.where(idx >= 0, c[np.maximum(idx, 0)], np.nan)
        oi = np.where(idx >= 0, oi[np.maximum(idx, 0)], 0)
        return Series(o, h, l, c, traded, oi, vol)

    def expiries(self) -> list[date]:
        if self._raw is None:
            self._load()
        return sorted(pd.unique(self._raw["expiry"]).tolist())

    def chain(self, expiry: date, cp: str) -> dict[int, Series]:
        """strike -> Series for one expiry and option type."""
        if self._raw is None:
            self._load()
        key = (expiry, cp)
        if key not in self._opt:
            sub = self._raw[(self._raw["expiry"] == expiry) & (self._raw["cp"] == cp)]
            self._opt[key] = {int(k): self._series(g) for k, g in sub.groupby("strike", sort=True)}
        return self._opt[key]

    def option(self, expiry: date, strike: int, cp: str) -> Series | None:
        return self.chain(expiry, cp).get(int(strike))

    def future(self, expiry: date) -> Series | None:
        if self._fut is None:
            path = config.MINUTE_DIR / f"{self.name}_FUTURE" / f"d={self.day}"
            self._fut = {}
            if path.exists():
                df = pq.read_table(path).to_pandas()
                df["i"] = np.searchsorted(self.grid, df["ts"].to_numpy())
                df = df[(df["i"] < self.n)]
                df = df[self.grid[df["i"].to_numpy()] == df["ts"].to_numpy()]
                self._fut = {k: self._series(g) for k, g in df.groupby("expiry")}
        return self._fut.get(expiry)

    # -- indicators. Every value at bar i uses only bars 0..i of today (or earlier days).
    def futures_list(self) -> list[date]:
        self.future(self.day)  # force the load
        return sorted(self._fut)

    def vwap(self) -> np.ndarray:
        """Session VWAP of the near-month future (spot has no volume)."""
        if "vwap" not in self._ind:
            out = np.full(self.n, np.nan)
            fl = self.futures_list()
            if fl:
                f = self._fut[fl[0]]
                typical = np.where(np.isfinite(f.h), (f.h + f.l + f.c) / 3, 0.0)
                cv = np.cumsum(f.v)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out = np.where(cv > 0, np.cumsum(typical * f.v) / cv, np.nan)
            self._ind["vwap"] = out
        return self._ind["vwap"]

    def sma(self, n: int) -> np.ndarray:
        key = f"sma{n}"
        if key not in self._ind:
            c = np.cumsum(np.insert(self.spot, 0, 0.0))
            out = np.full(self.n, np.nan)
            if self.n >= n:
                out[n - 1:] = (c[n:] - c[:-n]) / n
            self._ind[key] = out
        return self._ind[key]

    def ema(self, n: int) -> np.ndarray:
        key = f"ema{n}"
        if key not in self._ind:
            a, out = 2 / (n + 1), np.empty(self.n)
            out[0] = self.spot[0]
            for i in range(1, self.n):
                out[i] = a * self.spot[i] + (1 - a) * out[i - 1]
            self._ind[key] = out
        return self._ind[key]

    def opening_range(self, minutes: int) -> tuple[np.ndarray, np.ndarray]:
        """(high, low) of the first `minutes` bars; NaN until the range is complete."""
        key = f"orb{minutes}"
        if key not in self._ind:
            hi, lo = np.full(self.n, np.nan), np.full(self.n, np.nan)
            if self.n >= minutes:
                hi[minutes - 1:] = self.spot_h[:minutes].max()
                lo[minutes - 1:] = self.spot_l[:minutes].min()
            self._ind[key] = (hi, lo)
        return self._ind[key]

    def prev_close(self) -> float:
        """Last spot print of the previous session (NaN on the first day of data)."""
        if "pc" not in self._ind:
            sp = spot_frame(self.name)
            before = sp.index.searchsorted(self.grid[0])
            self._ind["pc"] = float(sp["c"].iloc[before - 1]) if before > 0 else float("nan")
        return self._ind["pc"]

    def covers(self, hhmm: str) -> bool:
        """True if HH:MM falls inside this day's session."""
        hh, mm = hhmm.split(":")
        m = int(hh) * 60 + int(mm)
        return int(self.minute_of_day[0]) <= m <= int(self.minute_of_day[-1])

    def index_at(self, hhmm: str) -> int:
        """Index of the first bar at or after HH:MM."""
        hh, mm = hhmm.split(":")
        return int(np.searchsorted(self.minute_of_day, int(hh) * 60 + int(mm)))
