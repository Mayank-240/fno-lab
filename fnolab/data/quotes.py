"""Live best bid/ask recorder for NIFTY options, so backtest slippage can be calibrated.

READ-ONLY, like fnolab.portfolio.kite_import, whose session handling it reuses: the api key
and the day's access token that ~/Desktop/marketdata_service already keeps are read at call
time by `kite_import._auth_header()`. This module never logs in, never refreshes a token,
never imports the data service's own code (whose client logs in by itself), and can
only GET the two paths in ALLOWED_PATHS. Key and token are never logged, returned or stored.

What is recorded (fixed, so days are comparable)
  universe  the two nearest NIFTY option expiries; on each, the 21 strikes nearest the money
            (ATM +-10 on that expiry's listed ladder), calls and puts = 84 options; plus the
            NIFTY 50 index and the near-month NIFTY future. The strike window is re-centred
            when spot has moved more than two strikes (on the nearest expiry's ladder).
  cadence   one snapshot a minute from 09:15:00 to 15:30:00 IST; every 5 seconds from
            09:19:00 to 09:20:55 and from 15:15:00 to 15:19:55 (the backtests' entry and exit).
            Snapshots sit on that fixed grid; `ts` is the grid slot, not the fetch time.
  method    REST polling of GET /quote (all 86 instruments in one request) - not the websocket.
  storage   data/quotes/d=YYYY-MM-DD/part-HHMMSS-HHMMSS.parquet, append-only, written
            atomically (temp file, fsync, rename) at least every FLUSH_SECONDS. Gap markers go to
            gaps-*.parquet in the same folder. A restart resumes after the last slot on disk and
            never writes a slot twice; slots that were missed are not back-filled.

Broker limits ASSUMED (not documented in the installed kiteconnect package, so UNVERIFIED):
  /quote takes up to 500 instruments per request and about 1 request per second;
  all endpoints together about 10 requests per second. This recorder sends one /quote request
  per slot (at most one every 5 seconds) and throttles to MIN_QUOTE_INTERVAL in any case.

Exit codes of `record`: 0 done / outside market hours / holiday, 1 could not start
(network), 2 the broker session is missing or rejected.
"""
from __future__ import annotations

import io
import math
import os
import time
import uuid
from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from fnolab.portfolio import kite_import

IST = ZoneInfo("Asia/Kolkata")
BASE = kite_import.BASE
ALLOWED_PATHS = ("/quote", "/instruments/NFO")
SPOT_KEY = "NSE:NIFTY 50"  # Kite's key for the index quote (unverified until a live session)
UNDERLYING = "NIFTY"
STRIKES_EACH_SIDE = 10
RECENTRE_STRIKES = 2
OPEN, CLOSE = dtime(9, 15), dtime(15, 30)
BASE_SECONDS, FAST_SECONDS = 60, 5
FAST_WINDOWS = ((dtime(9, 19), dtime(9, 21)), (dtime(15, 15), dtime(15, 20)))  # [start, end)
CALIBRATION_TIMES = ("09:20", "15:15")
EARLIEST_START = dtime(9, 0)  # earlier starts exit before reading any credential (yesterday's token may still be saved)
HOLIDAY_DECIDE_AT = dtime(9, 17)  # spot quote still from an earlier day by then: no session today
FLUSH_SECONDS = 120
MIN_QUOTE_INTERVAL = 1.0
MAX_PER_QUOTE = 500
DEFAULT_TICK = 0.05  # NIFTY option tick (unverified; the instrument file's tick_size is used when present)
SESSION_MESSAGE = ("The broker session is not valid today; log in with the data service, "
                   "then start the recorder again.")
COLUMNS = ["ts", "underlying", "expiry", "strike", "cp", "bid", "ask", "bid_qty", "ask_qty", "last",
           "volume", "oi", "spot", "tick_size", "tradingsymbol", "exch_ts", "fetched_at"]
FLOAT_COLS = ["strike", "bid", "ask", "bid_qty", "ask_qty", "last", "volume", "oi", "spot", "tick_size"]


class SessionInvalid(Exception):
    """The saved broker session is missing, from an earlier day, or was rejected. Never retried."""


class TransientError(Exception):
    """Network trouble, rate limiting or a server error: retried with backoff, then a gap marker."""


def default_root() -> Path:
    from fnolab import config

    return config.DATA_DIR / "quotes"


# ---------------------------------------------------------------- clock and cadence

class SystemClock:
    """Naive datetimes on the IST wall clock, whatever the Mac's own time zone is."""

    def now(self) -> datetime:
        return datetime.now(IST).replace(tzinfo=None, microsecond=0)

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


def day_slots(d: date) -> list[datetime]:
    """Every snapshot time of a session, in order (453 on a normal day)."""
    start, end = datetime.combine(d, OPEN), datetime.combine(d, CLOSE)
    out = set()
    t = start
    while t <= end:
        out.add(t)
        t += timedelta(seconds=BASE_SECONDS)
    for a, b in FAST_WINDOWS:
        t, stop = datetime.combine(d, a), datetime.combine(d, b)
        while t < stop:
            out.add(t)
            t += timedelta(seconds=FAST_SECONDS)
    return sorted(out)


def next_slot(now: datetime) -> datetime | None:
    """The first slot at or after `now` on the same day, or None once the session is over."""
    slots = day_slots(now.date())
    i = bisect_left(slots, now)
    return slots[i] if i < len(slots) else None


def is_session_window(now: datetime) -> bool:
    """A weekday between 09:00 and the close. Exchange holidays are detected later, from the spot quote."""
    return now.weekday() < 5 and EARLIEST_START <= now.time() <= CLOSE


# ---------------------------------------------------------------- universe

@dataclass(frozen=True)
class Contract:
    key: str
    cp: str  # CE, PE, FUT, SPOT
    expiry: date | None = None
    strike: float | None = None
    tick_size: float | None = None
    tradingsymbol: str = ""


class Universe:
    """The instruments to quote, chosen from the day's NFO instrument file."""

    def __init__(self, instruments: pd.DataFrame, today: date, each_side: int = STRIKES_EACH_SIDE,
                 recentre_after: int = RECENTRE_STRIKES, n_expiries: int = 2):
        df = instruments.copy()
        df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce").dt.date
        df = df[(df["name"] == UNDERLYING) & df["expiry"].notna() & (df["expiry"] >= today)]
        opts = df[df["instrument_type"].isin(["CE", "PE"])]
        futs = df[df["instrument_type"] == "FUT"].sort_values("expiry")
        self.expiries = sorted(opts["expiry"].unique())[:n_expiries]
        if not self.expiries:
            raise ValueError("the instrument file lists no live NIFTY options")
        self.each_side, self.recentre_after = each_side, recentre_after
        self.ladders = {e: sorted(opts.loc[opts["expiry"] == e, "strike"].astype(float).unique()) for e in self.expiries}
        self._contracts = {}
        for r in opts[opts["expiry"].isin(self.expiries)].itertuples(index=False):
            tick = float(r.tick_size) if "tick_size" in opts.columns and pd.notna(r.tick_size) else DEFAULT_TICK
            self._contracts[(r.expiry, float(r.strike), r.instrument_type)] = Contract(
                f"NFO:{r.tradingsymbol}", r.instrument_type, r.expiry, float(r.strike), tick, r.tradingsymbol)
        self.spot = Contract(SPOT_KEY, "SPOT", tradingsymbol="NIFTY 50")
        f = futs.iloc[0] if len(futs) else None
        self.future = None if f is None else Contract(f"NFO:{f['tradingsymbol']}", "FUT", f["expiry"], None,
                                                      float(f.get("tick_size", DEFAULT_TICK) or DEFAULT_TICK), f["tradingsymbol"])
        self.centre_index: int | None = None
        self.options: list[Contract] = []

    @staticmethod
    def _nearest(ladder: list[float], spot: float) -> int:
        return int(np.argmin([abs(k - spot) for k in ladder]))

    def centre(self, spot: float) -> None:
        self.options = []
        for e in self.expiries:
            ladder = self.ladders[e]
            i = self._nearest(ladder, spot)
            lo = max(0, min(i - self.each_side, len(ladder) - (2 * self.each_side + 1)))
            for k in ladder[lo:lo + 2 * self.each_side + 1]:
                self.options += [c for c in (self._contracts.get((e, k, "CE")), self._contracts.get((e, k, "PE"))) if c]
        self.centre_index = self._nearest(self.ladders[self.expiries[0]], spot)

    def needs_recentre(self, spot: float) -> bool:
        if self.centre_index is None:
            return True
        return abs(self._nearest(self.ladders[self.expiries[0]], spot) - self.centre_index) > self.recentre_after

    @property
    def centre_strike(self) -> float | None:
        return None if self.centre_index is None else self.ladders[self.expiries[0]][self.centre_index]

    def contracts(self) -> list[Contract]:
        return [self.spot] + ([self.future] if self.future else []) + self.options

    def keys(self) -> list[str]:
        return [c.key for c in self.contracts()]


# ---------------------------------------------------------------- storage

def _atomic_write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.parent / f".tmp-{uuid.uuid4().hex}.partial"
    try:
        with open(tmp, "wb") as fh:
            df.to_parquet(fh, index=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        dfd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        tmp.unlink(missing_ok=True)


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reindex(columns=COLUMNS)
    for c in FLOAT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in ("ts", "exch_ts", "fetched_at"):
        df[c] = pd.to_datetime(df[c], errors="coerce").astype("datetime64[ms]")
    df["expiry"] = pd.to_datetime(df["expiry"], errors="coerce").astype("datetime64[ms]")
    for c in ("underlying", "cp", "tradingsymbol"):
        df[c] = df[c].astype("string")
    return df


class QuoteStore:
    """Append-only Parquet parts for one day; nothing already written is ever rewritten."""

    def __init__(self, root: Path, day: date):
        self.folder = Path(root) / f"d={day.isoformat()}"
        self._rows: list[dict] = []
        self._gaps: list[dict] = []

    def last_slot(self) -> datetime | None:
        """The latest slot already on disk, as a snapshot or as a gap marker."""
        last = None
        for pattern, col in (("part-*.parquet", "ts"), ("gaps-*.parquet", "end")):
            for p in sorted(self.folder.glob(pattern)):
                try:
                    v = pd.read_parquet(p, columns=[col])[col].max()
                except Exception:  # an unreadable file is ignored, never deleted
                    continue
                if pd.notna(v) and (last is None or v > last):
                    last = pd.Timestamp(v).to_pydatetime()
        return last

    def add(self, rows: list[dict]) -> None:
        self._rows += rows

    def add_gap(self, start: datetime, end: datetime, n_slots: int, reason: str, fetched_at: datetime) -> None:
        self._gaps.append({"ts": start, "end": end, "n_slots": n_slots, "reason": reason, "fetched_at": fetched_at})

    @property
    def pending(self) -> int:
        return len(self._rows) + len(self._gaps)

    def _name(self, prefix: str, ts: pd.Series) -> Path:
        p = self.folder / f"{prefix}-{ts.min():%H%M%S}-{ts.max():%H%M%S}.parquet"
        return p if not p.exists() else self.folder / f"{p.stem}-{uuid.uuid4().hex[:6]}.parquet"

    def flush(self) -> None:
        if not self.pending:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        if self._rows:
            df = _typed(pd.DataFrame(self._rows))
            _atomic_write(df, self._name("part", df["ts"]))
            self._rows = []
        if self._gaps:
            g = pd.DataFrame(self._gaps)
            for c in ("ts", "end", "fetched_at"):
                g[c] = pd.to_datetime(g[c]).astype("datetime64[ms]")
            g["n_slots"] = g["n_slots"].astype("int64")
            g["reason"] = g["reason"].astype("string")
            _atomic_write(g, self._name("gaps", g["ts"]))
            self._gaps = []


# ---------------------------------------------------------------- the recorder

class Recorder:
    """Broker-agnostic: `fetch(keys) -> {key: {bid, ask, bid_qty, ask_qty, last, volume, oi, ts}}`.

    `fetch` raises SessionInvalid (stop, exit 2) or TransientError (retry, then gap marker).
    `clock` has now() -> naive IST datetime and sleep(seconds)."""

    def __init__(self, fetch: Callable[[list[str]], dict], universe: Universe, store: QuoteStore, clock,
                 log: Callable[[str], None] = print, flush_seconds: int = FLUSH_SECONDS):
        self.fetch, self.universe, self.store, self.clock, self.log = fetch, universe, store, clock, log
        self.flush_seconds = flush_seconds
        self.snapshots = 0
        self.gap_slots = 0

    def _fetch_with_retry(self, keys: list[str], deadline: datetime) -> dict | None:
        """Backoff 1, 2, 4, ... seconds while there is time before the next slot."""
        delay = 1
        while True:
            try:
                return self.fetch(keys)
            except TransientError as e:
                if self.clock.now() + timedelta(seconds=delay) >= deadline:
                    self.log(f"  {e}; giving up on this snapshot")
                    return None
                self.clock.sleep(delay)
                delay = min(delay * 2, 30)

    def _rows(self, slot: datetime, data: dict, fetched_at: datetime) -> list[dict]:
        spot = (data.get(self.universe.spot.key) or {}).get("last")
        rows = []
        for c in self.universe.contracts():
            q = data.get(c.key)
            if q is None:
                continue
            rows.append({"ts": slot, "underlying": UNDERLYING, "expiry": c.expiry, "strike": c.strike, "cp": c.cp,
                         "bid": q.get("bid"), "ask": q.get("ask"), "bid_qty": q.get("bid_qty"), "ask_qty": q.get("ask_qty"),
                         "last": q.get("last"), "volume": q.get("volume"), "oi": q.get("oi"), "spot": spot,
                         "tick_size": c.tick_size, "tradingsymbol": c.tradingsymbol, "exch_ts": q.get("ts"),
                         "fetched_at": fetched_at})
        return rows

    def run(self, until: datetime | None = None) -> int:
        now = self.clock.now()
        if not is_session_window(now):
            self.log("Outside market hours (weekdays 09:00-15:30 IST); nothing to record.")
            return 0
        day = now.date()
        slots = day_slots(day)
        resume_after = self.store.last_slot()
        if resume_after:
            self.log(f"Resuming {self.store.folder.name} after {resume_after:%H:%M:%S}.")
        last_done = resume_after
        session_confirmed = False
        last_flush = now
        try:
            while True:
                if (self.clock.now() - last_flush).total_seconds() >= self.flush_seconds:
                    self.store.flush()  # also during long outages, so gap markers reach the disk
                    last_flush = self.clock.now()
                now = self.clock.now()
                i = bisect_left(slots, now)
                while i < len(slots) and last_done is not None and slots[i] <= last_done:
                    i += 1
                if i >= len(slots) or (until is not None and slots[i] > until):
                    break
                slot = slots[i]
                if slot > now:
                    self.clock.sleep((slot - now).total_seconds())
                deadline = slots[i + 1] if i + 1 < len(slots) else slot + timedelta(seconds=BASE_SECONDS)
                if self.universe.centre_index is None:
                    first = self._fetch_with_retry([self.universe.spot.key], deadline)
                    spot = (first or {}).get(self.universe.spot.key, {}).get("last")
                    if spot is None:
                        self._gap(slot, slot, 1, "spot quote unavailable")
                        last_done = slot
                        continue
                    self.universe.centre(spot)
                    self.log(f"Strike window centred at {self.universe.centre_strike:g} (spot {spot:g}).")
                data = self._fetch_with_retry(self.universe.keys(), deadline)
                fetched_at = self.clock.now()
                if data is None:
                    self._gap(slot, slot, 1, "network or broker error after retries")
                    last_done = slot
                    continue
                spot_q = data.get(self.universe.spot.key) or {}
                if not session_confirmed:
                    ets = spot_q.get("ts")
                    if ets is not None and pd.notna(ets) and pd.Timestamp(ets).date() < day:
                        if slot.time() >= HOLIDAY_DECIDE_AT:
                            self.store._rows, self.store._gaps = [], []
                            self.log("The index quote has not moved today: treating today as a market holiday.")
                            return 0
                        last_done = slot  # pre-open leftovers: not stored
                        continue
                    session_confirmed = True
                    first_slot = slots[0] if resume_after is None else min((s for s in slots if s > resume_after), default=slot)
                    missed = [s for s in slots if first_slot <= s < slot]
                    if missed:
                        self._gap(missed[0], missed[-1], len(missed), "not recorded before this start (recorder not running, or index quote not yet live)")
                elif last_done is not None:
                    skipped = [s for s in slots if last_done < s < slot]
                    if skipped:  # the Mac slept or a fetch ran long
                        self._gap(skipped[0], skipped[-1], len(skipped), "slots skipped (Mac asleep or a slow fetch)")
                self.store.add(self._rows(slot, data, fetched_at))
                self.snapshots += 1
                last_done = slot
                spot = spot_q.get("last")
                if spot is not None and self.universe.needs_recentre(spot):
                    old = self.universe.centre_strike
                    self.universe.centre(spot)
                    self.log(f"Spot {spot:g}: strike window moved from {old:g} to {self.universe.centre_strike:g}.")
        except SessionInvalid:
            self.store.flush()
            self.log(SESSION_MESSAGE)
            return 2
        finally:
            self.store.flush()
        self.log(f"Done: {self.snapshots} snapshots, {self.gap_slots} slots in gap markers, in {self.store.folder}.")
        return 0

    def _gap(self, start: datetime, end: datetime, n: int, reason: str) -> None:
        self.gap_slots += n
        self.store.add_gap(start, end, n, reason, self.clock.now())
        self.log(f"  gap {start:%H:%M:%S}-{end:%H:%M:%S} ({n} slots): {reason}")


# ---------------------------------------------------------------- the Kite adapter (read-only)

def _price(levels) -> tuple[float | None, float | None]:
    try:
        lvl = levels[0]
        p, q = float(lvl.get("price") or 0), float(lvl.get("quantity") or 0)
    except (IndexError, TypeError, AttributeError, ValueError):
        return None, None
    return (p, q) if p > 0 and q > 0 else (None, None)  # Kite sends 0 for an empty side


class KiteQuotes:
    """GET /instruments/NFO once and GET /quote per snapshot, with the session fnolab already reads."""

    def __init__(self, header_fn: Callable[[], dict] = kite_import._auth_header, min_interval: float = MIN_QUOTE_INTERVAL,
                 sleep: Callable[[float], None] = time.sleep, monotonic: Callable[[], float] = time.monotonic):
        self._header_fn, self._min_interval, self._sleep, self._mono = header_fn, min_interval, sleep, monotonic
        self._headers: dict | None = None
        self._last_call = -math.inf

    def _auth(self) -> dict:
        if self._headers is None:
            try:
                self._headers = self._header_fn()
            except kite_import.KiteUnavailable:
                raise SessionInvalid(SESSION_MESSAGE) from None
        return self._headers

    def _get(self, path: str, params=None):
        if path not in ALLOWED_PATHS:  # nothing else can ever be requested
            raise ValueError("endpoint not allowed")
        headers = self._auth()
        wait = self._min_interval - (self._mono() - self._last_call)
        if wait > 0:
            self._sleep(wait)
        self._last_call = self._mono()
        try:
            r = requests.get(BASE + path, headers=headers, params=params, timeout=10)
        except requests.RequestException as e:
            raise TransientError(f"could not reach Kite ({type(e).__name__})") from None
        if r.status_code in (401, 403):
            self._headers = None
            raise SessionInvalid(SESSION_MESSAGE)
        if r.status_code != 200:
            raise TransientError(f"Kite answered with status {r.status_code}")
        return r

    def instruments(self) -> pd.DataFrame:
        r = self._get("/instruments/NFO")
        try:
            return pd.read_csv(io.StringIO(r.text))
        except Exception:
            raise TransientError("Kite sent an instrument file this recorder does not understand") from None

    def fetch(self, keys: list[str]) -> dict:
        out = {}
        for i in range(0, len(keys), MAX_PER_QUOTE):
            r = self._get("/quote", params=[("i", k) for k in keys[i:i + MAX_PER_QUOTE]])
            try:
                data = r.json()["data"] or {}
            except (ValueError, KeyError, TypeError):
                raise TransientError("Kite sent a quote reply this recorder does not understand") from None
            for k, q in data.items():
                depth = q.get("depth") or {}
                bid, bid_qty = _price(depth.get("buy"))
                ask, ask_qty = _price(depth.get("sell"))
                ts = q.get("timestamp") or q.get("last_trade_time")
                out[k] = {"bid": bid, "ask": ask, "bid_qty": bid_qty, "ask_qty": ask_qty, "last": q.get("last_price"),
                          "volume": q.get("volume"), "oi": q.get("oi"),
                          "ts": pd.to_datetime(ts, errors="coerce") if ts else None}
        return out


def record(source=None, clock=None, root: Path | None = None, log: Callable[[str], None] = print,
           until: datetime | None = None) -> int:
    """Everything `fnolab quotes record` does. Returns the exit code. Never logs in."""
    clock = clock or SystemClock()
    now = clock.now()
    if not is_session_window(now):  # decided before any credential is read
        log("Outside market hours (weekdays 09:00-15:30 IST); nothing to record.")
        return 0
    source = source or KiteQuotes()
    root = Path(root or default_root())
    try:
        delay = 5
        while True:
            try:
                instruments = source.instruments()
                break
            except TransientError as e:
                if not is_session_window(clock.now()) or delay > 120:
                    log(f"Could not load the instrument list ({e}); giving up for today.")
                    return 1
                log(f"Instrument list: {e}; retrying in {delay}s.")
                clock.sleep(delay)
                delay *= 2
        universe = Universe(instruments, now.date())
    except SessionInvalid:
        log(SESSION_MESSAGE)
        return 2
    except ValueError as e:
        log(f"Cannot choose the instruments: {e}.")
        return 1
    log(f"Recording NIFTY quotes for {now.date()}: expiries {', '.join(map(str, universe.expiries))}, "
        f"future {universe.future.tradingsymbol if universe.future else 'none'}.")
    return Recorder(source.fetch, universe, QuoteStore(root, now.date()), clock, log=log).run(until=until)


def cli_record() -> int:
    """`fnolab quotes record`: one recorder at a time; a stop signal still flushes what is buffered."""
    import fcntl
    import signal

    root = default_root()
    root.mkdir(parents=True, exist_ok=True)
    lock = open(root / ".recorder.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Another quote recorder is already running; this one exits.")
        return 0
    def on_term(*_):
        raise SystemExit(0)  # unwinds through Recorder.run's finally, which flushes

    def log(m: str) -> None:
        print(f"{SystemClock().now():%Y-%m-%d %H:%M:%S} {m}", flush=True)

    previous = signal.signal(signal.SIGTERM, on_term)
    try:
        return record(root=root, log=log)
    finally:
        signal.signal(signal.SIGTERM, previous)
        lock.close()


# ---------------------------------------------------------------- calibration output

def load(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root or default_root())
    parts = sorted(root.glob("d=*/part-*.parquet"))
    gaps = sorted(root.glob("d=*/gaps-*.parquet"))
    q = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else _typed(pd.DataFrame())
    g = pd.concat([pd.read_parquet(p) for p in gaps], ignore_index=True) if gaps else pd.DataFrame(
        columns=["ts", "end", "n_slots", "reason", "fetched_at"])
    return q, g


def _bucket(m: int) -> str:
    if m == 0:
        return "ATM"
    side = "OTM" if m > 0 else "ITM"
    a = abs(m)
    return f"{side} {'1-2' if a <= 2 else '3-5' if a <= 5 else '6+'}"


def spread_table(root: Path | None = None, times=CALIBRATION_TIMES, quotes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Median quoted spread by time, expiry (near/next) and moneyness, in rupees, ticks and % of mid.

    Moneyness is strikes out of the money (OTM positive, for calls and puts alike), counted with the
    expiry's strike gap that day. Quotes with a missing or zero side, or crossed (ask < bid), are
    excluded and counted in `n_excluded`. Each time block also has an "all" row."""
    q = load(root)[0] if quotes is None else quotes
    cols = ["time", "expiry_rank", "moneyness", "n", "n_excluded", "median_spread_rs", "median_spread_ticks",
            "median_spread_pct_mid", "p90_spread_ticks", "days"]
    if q.empty:
        return pd.DataFrame(columns=cols)
    q = q[q["cp"].isin(["CE", "PE"])].copy()
    q["ts"] = pd.to_datetime(q["ts"])
    q["time"] = q["ts"].dt.strftime("%H:%M:%S").str[:5].where(q["ts"].dt.second == 0)
    q = q[q["time"].isin(list(times))]
    if q.empty:
        return pd.DataFrame(columns=cols)
    q["day"] = q["ts"].dt.date
    q["expiry"] = pd.to_datetime(q["expiry"])
    rank = q.groupby("day")["expiry"].transform(lambda s: s.rank(method="dense"))
    q["expiry_rank"] = rank.map({1.0: "near", 2.0: "next"}).fillna("later")
    step = q.groupby(["day", "expiry"])["strike"].transform(
        lambda s: float(np.median(np.diff(np.sort(s.unique())))) if s.nunique() > 1 else np.nan)
    otm = np.where(q["cp"] == "CE", q["strike"] - q["spot"], q["spot"] - q["strike"])
    m = np.round(otm / step)
    q["moneyness"] = [(_bucket(int(x)) if pd.notna(x) else "unknown") for x in m]
    valid = q["bid"].gt(0) & q["ask"].gt(0) & q["ask"].ge(q["bid"])
    q["valid"] = valid
    q["spread"] = (q["ask"] - q["bid"]).where(valid)
    q["mid"] = ((q["ask"] + q["bid"]) / 2).where(valid)
    q["ticks"] = q["spread"] / q["tick_size"].fillna(DEFAULT_TICK)
    q["pct"] = q["spread"] / q["mid"] * 100

    def agg(g: pd.DataFrame) -> pd.Series:
        v = g[g["valid"]]
        return pd.Series({"n": len(v), "n_excluded": int((~g["valid"]).sum()),
                          "median_spread_rs": v["spread"].median(), "median_spread_ticks": v["ticks"].median(),
                          "median_spread_pct_mid": v["pct"].median(), "p90_spread_ticks": v["ticks"].quantile(0.9),
                          "days": g["day"].nunique()})

    order = {"ITM 6+": 0, "ITM 3-5": 1, "ITM 1-2": 2, "ATM": 3, "OTM 1-2": 4, "OTM 3-5": 5, "OTM 6+": 6, "unknown": 7, "all": 8}
    by = q.groupby(["time", "expiry_rank", "moneyness"]).apply(agg, include_groups=False).reset_index()
    alls = q.groupby(["time", "expiry_rank"]).apply(agg, include_groups=False).reset_index().assign(moneyness="all")
    out = pd.concat([by, alls], ignore_index=True)
    out["_o"] = out["moneyness"].map(order)
    out = out.sort_values(["time", "expiry_rank", "_o"]).drop(columns="_o").reset_index(drop=True)
    for c in ("n", "n_excluded", "days"):
        out[c] = out[c].astype(int)
    return out[cols]


def _ranges(slots: list[datetime]) -> str:
    if not slots:
        return ""
    out, start, prev = [], slots[0], slots[0]
    full = {s: i for i, s in enumerate(day_slots(slots[0].date()))}
    for s in slots[1:]:
        if full[s] != full[prev] + 1:
            out.append((start, prev))
            start = s
        prev = s
    out.append((start, prev))
    return ", ".join(f"{a:%H:%M:%S}" if a == b else f"{a:%H:%M:%S}-{b:%H:%M:%S}" for a, b in out)


def status_text(root: Path | None = None) -> str:
    q, g = load(root)
    if q.empty and g.empty:
        return f"No quotes recorded yet in {Path(root or default_root())}. Start with: uv run fnolab quotes record"
    lines = ["Recorded days (a session has 453 slots: 376 one-minute, 77 extra five-second):"]
    q["ts"] = pd.to_datetime(q["ts"])
    gday = pd.to_datetime(g["ts"]).dt.date if not g.empty else pd.Series(dtype=object)
    for day in sorted(set(q["ts"].dt.date) | set(gday)):
        d = q[q["ts"].dt.date == day]
        have = set(d["ts"].dt.to_pydatetime())
        expected = day_slots(day)
        missing = [s for s in expected if s not in have]
        n_opt = d[d["cp"].isin(["CE", "PE"])].groupby("ts").size()
        gd = g[gday == day] if not g.empty else g
        lines.append(f"  {day}  {len(have)}/{len(expected)} snapshots, {int(n_opt.median()) if len(n_opt) else 0} options each "
                     f"(median), {len(missing)} slots missing")
        if missing:
            lines.append(f"      missing: {_ranges(missing)}")
        for r in gd.itertuples(index=False):
            lines.append(f"      gap marker {pd.Timestamp(r.ts):%H:%M:%S}-{pd.Timestamp(r.end):%H:%M:%S} ({r.n_slots}): {r.reason}")
    t = spread_table(quotes=q)
    lines.append("")
    if t.empty:
        lines.append(f"No snapshots at {' or '.join(CALIBRATION_TIMES)} yet, so no spread table.")
    else:
        lines.append("Quoted spread at the backtests' entry and exit times (medians; spread = ask - bid):")
        show = t.copy()
        for c, f in (("median_spread_rs", "{:.2f}"), ("median_spread_ticks", "{:.1f}"), ("median_spread_pct_mid", "{:.2f}%"),
                     ("p90_spread_ticks", "{:.1f}")):
            show[c] = show[c].map(lambda x, f=f: f.format(x) if pd.notna(x) else "-")
        show.columns = ["time", "expiry", "moneyness", "n", "excluded", "Rs", "ticks", "% of mid", "p90 ticks", "days"]
        lines.append(show.to_string(index=False))
        lines.append("Excluded = a side missing or zero, or ask below bid. Moneyness counts strikes out of the money.")
    return "\n".join(lines)


def schedule_text(project_root: str) -> str:
    label = "com.fnolab.quotes"
    plist = f"~/Library/LaunchAgents/{label}.plist"
    py = f"{project_root}/.venv/bin/python"
    log = f"{project_root}/data/quotes/recorder.log"
    days = "\n".join(f"    <dict><key>Weekday</key><integer>{d}</integer><key>Hour</key><integer>9</integer>"
                     f"<key>Minute</key><integer>10</integer></dict>" for d in range(1, 6))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{label}</string>
  <key>ProgramArguments</key>
  <array>
    <string>{py}</string><string>-m</string><string>fnolab</string><string>quotes</string><string>record</string>
  </array>
  <key>WorkingDirectory</key><string>{project_root}</string>
  <key>StartCalendarInterval</key>
  <array>
{days}
  </array>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
  <key>EnvironmentVariables</key><dict><key>PYTHONUNBUFFERED</key><string>1</string></dict>
</dict>
</plist>

# Nothing has been installed. This starts the quote recorder at 09:10 on weekdays; it waits for
# 09:15, records until 15:30 and exits. It also starts when you log in to the Mac (RunAtLoad), so
# after a sudden restart during market hours it carries on in the same day folder without
# duplicating anything; a start outside 09:00-15:30 IST on a weekday exits at once without reading
# any login. Note: `launchctl bootstrap` below starts it immediately, so if you install it during
# market hours it begins recording straight away.
#
# IMPORTANT - the broker session:
#   Kite access tokens expire every morning around 06:00 IST. The recorder only reuses the login
#   that marketdata_service saved that morning. It will NEVER log in itself: if today's login is
#   missing or rejected it stops with exit code 2 and the message
#     "{SESSION_MESSAGE}"
#   So log in with the data service each trading morning before 09:10 (or have its own automatic
#   login run before then), otherwise no quotes are recorded that day.
#
# launchd uses the Mac's own time zone: 09:10 assumes the Mac is set to India time.
# The Mac must be awake; a sleeping Mac records nothing (the gaps are shown by `fnolab quotes status`).
#
# To install (two commands, run them yourself):
#   mkdir -p {project_root}/data/quotes && uv run --project {project_root} fnolab quotes schedule | sed -n '1,/<\\/plist>/p' > {plist}
#   launchctl bootstrap gui/$(id -u) {plist}
# To remove:
#   launchctl bootout gui/$(id -u)/{label} && rm {plist}
# Log: {log}"""
