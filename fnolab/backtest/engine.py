"""Minute-bar backtest engine.

Timing rules (no look-ahead):
  * A strategy sees bar i only after it has closed; anything it orders fills at the
    OPEN of bar i+1 (or at the close of the last bar of the day).
  * Per-leg stop-loss/target are resting orders checked against each bar's high/low.
    A gap through the level fills at the bar open. If stop and target are both inside
    one bar, the stop is assumed to have come first.
  * Sessions that do not open at 09:15 (Muhurat trading) are skipped.
  * On expiry day, whatever is still open settles at intrinsic value off the exchange's
    final settlement price (the index's official close) where the daily index file has
    it: NIFTY and BANKNIFTY from 2021. Otherwise the last spot print is used and counted
    as a warning.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from fnolab import config
from fnolab.data.minute import DayData, monthly_expiries, trading_days
from fnolab.options import bs
from fnolab.reference import margin as margin_model
from fnolab.reference import rules

TICK = 0.05


def _round_tick(x: float) -> float:
    return round(round(x / TICK) * TICK, 2)


@dataclass
class Position:
    id: int
    cp: str  # CE / PE / FUT
    expiry: date
    strike: int
    side: int  # +1 long, -1 short
    lots: int
    lot: int
    lot_source: str
    entry_ts: pd.Timestamp
    entry_px: float
    tag: str = ""
    group: int = 0
    sl: float | None = None
    target: float | None = None
    exit_ts: pd.Timestamp | None = None
    exit_px: float | None = None
    exit_reason: str = ""
    costs: float = 0.0
    stale_fills: int = 0
    mark: float = 0.0
    spot_at_entry: float = 0.0
    meta: dict = field(default_factory=dict)
    trail_pct: float | None = None
    best: float = 0.0  # most favourable close since entry, for trailing stops

    @property
    def qty(self) -> int:
        return self.lots * self.lot

    @property
    def is_open(self) -> bool:
        return self.exit_ts is None

    def points(self, px: float | None = None) -> float:
        px = self.mark if px is None else px
        return (px - self.entry_px) * self.side

    def pnl(self, px: float | None = None) -> float:
        return self.points(px) * self.qty


@dataclass
class _Order:
    action: str  # open / close
    pos: Position | None = None
    spec: dict | None = None
    reason: str = ""


class Context:
    """What a strategy can see and do. Created once per run."""

    def __init__(self, name: str, slippage_pct: float, costs: bool, max_expiry_days: int,
                 fill: dict | None = None, track_margin: bool = False):
        self.fill = fill or {}
        self.track_margin = track_margin
        self.margin_kind = "commodity" if config.UNDERLYINGS[name]["exchange"] == "MCX" else "index"
        self.day_peak_margin = 0.0
        self._margin_fallback: set = set()
        self.name = name
        self.exchange = config.UNDERLYINGS[name]["exchange"]
        self.step = config.UNDERLYINGS[name]["strike_step"]
        self.ladder = bool(config.UNDERLYINGS[name].get("strike_ladder"))
        self.slippage = slippage_pct / 100
        self.use_costs = costs
        self.max_expiry_days = max_expiry_days
        self.days = trading_days(name)
        self._day_index = {d: i for i, d in enumerate(self.days)}
        self.monthlies = monthly_expiries(name)
        self.positions: list[Position] = []
        self.closed: list[Position] = []
        self._orders: list[_Order] = []
        self._next_id = 1
        self.day: DayData | None = None
        self.i = 0
        self.state: dict = {}  # free for strategies; survives across days
        self.warnings: dict[str, int] = {}

    # ---- clock and prices
    @property
    def today(self) -> date:
        return self.day.day

    @property
    def now(self) -> pd.Timestamp:
        return pd.Timestamp(self.day.grid[self.i])

    @property
    def hhmm(self) -> str:
        m = int(self.day.minute_of_day[self.i])
        return f"{m // 60:02d}:{m % 60:02d}"

    @property
    def spot(self) -> float:
        return float(self.day.spot[self.i])

    def bar(self, hhmm: str) -> int:
        return self.day.index_at(hhmm)

    def value(self, name) -> float:
        """An indicator or price as of the current bar's close. Names: spot, day_open,
        prev_close, vwap, sma:N, ema:N, orb_high:N, orb_low:N, vix (previous close),
        gap_pct, day_change_pct, or a plain number."""
        if isinstance(name, (int, float)):
            return float(name)
        d, i = self.day, self.i
        key, _, arg = str(name).partition(":")
        if key == "spot":
            return float(d.spot[i])
        if key == "day_open":
            return float(d.spot_o[0])
        if key == "prev_close":
            return d.prev_close()
        if key == "vwap":
            return float(d.vwap()[i])
        if key in ("sma", "ema"):
            return float(getattr(d, key)(int(arg or 20))[i])
        if key in ("orb_high", "orb_low"):
            hi, lo = d.opening_range(int(arg or 15))
            return float((hi if key == "orb_high" else lo)[i])
        if key == "vix":
            return rules.vix_prev_close(self.today)
        if key == "gap_pct":
            return (float(d.spot_o[0]) / d.prev_close() - 1) * 100
        if key == "day_change_pct":
            return (float(d.spot[i]) / d.prev_close() - 1) * 100
        try:
            return float(name)
        except ValueError:
            raise ValueError(f"unknown indicator {name!r}")

    def price(self, expiry: date, strike: int, cp: str) -> float:
        """Last traded close as of the current bar (NaN if it has not traded today)."""
        s = self.day.future(expiry) if cp == "FUT" else self.day.option(expiry, strike, cp)
        return float(s.c[self.i]) if s is not None else float("nan")

    # ---- expiries
    def expiry(self, rule: str = "weekly") -> date | None:
        """weekly | next_weekly | monthly | next_monthly, relative to today."""
        if rule in ("weekly", "next_weekly"):
            ex = [e for e in self.day.expiries() if e >= self.today]
            k = 0 if rule == "weekly" else 1
        else:
            ex = [e for e in self.monthlies if e >= self.today]
            k = 0 if rule == "monthly" else 1
        return ex[k] if len(ex) > k else None

    def expiry_after(self, rule: str, min_dte: int) -> date | None:
        """First expiry of the rule's series (weekly or monthly) more than min_dte trading days away."""
        series = self.day.expiries() if "weekly" in rule else self.monthlies
        for e in series:
            if e >= self.today and self.dte(e) > min_dte:
                return e
        return None

    def dte(self, expiry: date) -> int:
        """Trading days from today to expiry (0 on expiry day)."""
        i = self._day_index[self.today]
        j = self._day_index.get(expiry)
        if j is not None:
            return j - i
        return int(np.busday_count(self.today, expiry))

    # ---- strike selection
    def chain_now(self, expiry: date, cp: str) -> tuple[np.ndarray, np.ndarray]:
        ch = self.day.chain(expiry, cp)
        ks = np.array(sorted(ch), dtype=float)
        px = np.array([ch[int(k)].c[self.i] for k in ks])
        return ks, px

    def time_to_expiry(self, expiry: date) -> float:
        end = pd.Timestamp(expiry) + pd.Timedelta(hours=15, minutes=30)
        return max((end - self.now).total_seconds(), 60) / (365 * 86400)

    def forward(self, expiry: date) -> float:
        kc, pc = self.chain_now(expiry, "CE")
        kp, pp = self.chain_now(expiry, "PE")
        common, ic, ip = np.intersect1d(kc, kp, return_indices=True)
        return bs.forward_from_parity(common, pc[ic], pp[ip], self.spot)

    def select_strike(self, expiry: date, cp: str, by: str = "atm", value: float = 0) -> int | None:
        """by='atm': value = strikes away from ATM (off spot), positive = out of the money.
        by='atm_forward': same, but ATM is taken off the synthetic future (put-call parity).
        by='premium': strike whose price is closest to value.
        by='delta': strike whose |delta| is closest to value (0-1).
        by='pct_otm': strike closest to value % out of the money."""
        ks, px = self.chain_now(expiry, cp)
        live = np.isfinite(px)
        if not live.any():
            return None
        sign = 1 if cp == "CE" else -1
        if by in ("atm", "atm_forward"):
            ref = self.spot if by == "atm" else self.forward(expiry)
            if self.ladder:  # count along the strikes listed today: the exchange has changed the gap over time
                j = np.where(live)[0]
                a = int(np.argmin(np.abs(ks[j] - ref))) + sign * int(round(value))
                return int(ks[j[min(max(a, 0), len(j) - 1)]])
            target = round(ref / self.step) * self.step + sign * value * self.step
        elif by == "pct_otm":
            target = self.spot * (1 + sign * value / 100)
        elif by == "premium":
            j = np.where(live)[0]
            return int(ks[j[np.argmin(np.abs(px[j] - value))]])
        elif by == "delta":
            F, T = self.forward(expiry), self.time_to_expiry(expiry)
            iv = bs.implied_vol(px, F, ks, T, cp == "CE")
            ok = np.isfinite(iv)
            if not ok.any():
                return None
            d, *_ = bs.greeks(F, ks[ok], T, iv[ok], cp == "CE")
            return int(ks[ok][np.argmin(np.abs(np.abs(d) - value))])
        else:
            raise ValueError(f"unknown strike rule {by!r}")
        j = np.where(live)[0]
        return int(ks[j[np.argmin(np.abs(ks[j] - target))]])

    # ---- orders
    def open(self, side: str | int, cp: str, expiry: date, strike: int = 0, lots: int = 1,
             sl_pct: float | None = None, target_pct: float | None = None, tag: str = "",
             group: int = 0, trail_pct: float | None = None, **meta) -> None:
        """Queue an entry for the next bar open. sl_pct/target_pct are % of the fill price.
        trail_pct keeps the stop that far from the best close seen since entry."""
        s = side if isinstance(side, int) else (1 if side.upper() == "BUY" else -1)
        self._orders.append(_Order("open", spec=dict(side=s, cp=cp, expiry=expiry, strike=int(strike), lots=lots,
                                                     sl_pct=sl_pct, target_pct=target_pct, tag=tag, group=group,
                                                     trail_pct=trail_pct, meta=meta)))

    def close(self, pos: Position, reason: str = "exit") -> None:
        if pos.is_open and not any(o.pos is pos for o in self._orders):
            self._orders.append(_Order("close", pos=pos, reason=reason))

    def close_all(self, reason: str = "exit") -> None:
        for p in self.positions:
            self.close(p, reason)

    @property
    def open_pnl(self) -> float:
        return sum(p.pnl() for p in self.positions)

    def warn(self, key: str) -> None:
        self.warnings[key] = self.warnings.get(key, 0) + 1

    # ---- internals
    def _series(self, p_or_spec) -> object:
        g = (lambda k: p_or_spec[k]) if isinstance(p_or_spec, dict) else (lambda k: getattr(p_or_spec, k))
        return self.day.future(g("expiry")) if g("cp") == "FUT" else self.day.option(g("expiry"), g("strike"), g("cp"))

    def _fill_px(self, s, i: int, at_close: bool) -> tuple[float, bool]:
        """(price, stale). Stale = no trade printed in that bar; last known price is used."""
        if s is None:
            return float("nan"), True
        if at_close:
            return float(s.c[i]), not bool(s.traded[i])
        if np.isfinite(s.o[i]):
            return float(s.o[i]), not bool(s.traded[i])
        return float(s.c[i - 1]) if i > 0 else float("nan"), True

    def _slip(self, px: float, s, i: int) -> float:
        """Slippage in price terms for a market fill at bar i.

        flat (default): slippage_pct of the price.
        liquidity: the same, scaled up when the bar had little or no volume, and never
        less than min_ticks ticks - so a Rs 1 option cannot fill at a 0.5-paisa cost.
        The archive has no bid/ask, so this is a model, not a measurement.
        """
        base = px * self.slippage
        if self.fill.get("model") != "liquidity":
            return base
        vol = float(s.v[i]) if s is not None and s.v is not None else 0.0
        mult = 3.0 if vol <= 0 else 2.0 if vol < float(self.fill.get("thin_volume", 500)) else 1.0
        return max(base * mult, float(self.fill.get("min_ticks", 1)) * TICK)

    def margin_now(self) -> float:
        """Estimated margin for the open positions at the current bar."""
        if not self.positions:
            return 0.0
        legs = [{"cp": p.cp, "strike": p.strike, "side": p.side, "qty": p.qty, "price": p.mark,
                 "t_years": self.time_to_expiry(p.expiry), "expiry": p.expiry} for p in self.positions]
        est = margin_model.estimate(legs, self.spot, self.margin_kind, self.name, self.today)
        if est["source"] == "fallback" and self.today not in self._margin_fallback:
            self._margin_fallback.add(self.today)
            self.warn("margin estimated with fallback scan ranges (no exchange risk file before that day for this underlying)")
        return est["total"]

    def book_greeks(self) -> tuple[float, float]:
        """(net delta in units of the underlying, net vega in rupees per volatility point) of the
        open positions at the current bar. Reporting only; nothing in the engine acts on it."""
        delta = vega = 0.0
        fwd: dict = {}
        for p in self.positions:
            signed = p.side * p.qty
            if p.cp == "FUT":
                delta += signed
                continue
            if p.expiry not in fwd:
                try:
                    fwd[p.expiry] = self.forward(p.expiry)
                except Exception:  # no chain for that expiry today
                    fwd[p.expiry] = self.spot
            F, T, call = fwd[p.expiry], self.time_to_expiry(p.expiry), p.cp == "CE"
            K = np.array([float(p.strike)])
            iv = bs.implied_vol(np.array([p.mark]), F, K, T, call)[0]
            if np.isfinite(iv):
                d, _, _, v = bs.greeks(F, K, T, np.array([iv]), call)
                delta += signed * float(d[0])
                vega += signed * float(v[0])
            else:  # price at or below intrinsic: it behaves like the underlying, or like nothing
                itm = (F > p.strike) if call else (F < p.strike)
                delta += signed * ((1.0 if call else -1.0) if itm else 0.0)
        return delta, vega

    def _note_margin(self) -> None:
        if self.track_margin:
            self.day_peak_margin = max(self.day_peak_margin, self.margin_now())

    def _charge(self, p: Position, side: int, px: float) -> None:
        if self.use_costs:
            kind = "FUT" if p.cp == "FUT" else "OPT"
            p.costs += sum(rules.trade_charges(self.exchange, kind, side, px, p.qty, self.today).values())

    def _do_close(self, p: Position, px: float, ts, reason: str, stale: bool = False, slip: bool = True) -> None:
        if slip:
            amt = self._slip(px, self._series(p), self.i)
            px = max(_round_tick(px - p.side * amt), TICK if p.cp != "FUT" else 0)
            self._charge(p, -p.side, px)
        p.exit_px, p.exit_ts, p.exit_reason = px, pd.Timestamp(ts), reason
        p.stale_fills += int(stale)
        p.mark = px
        self.positions.remove(p)
        self.closed.append(p)

    def _execute(self, i: int, at_close: bool) -> None:
        orders, self._orders = self._orders, []
        ts = self.day.grid[i]
        for o in orders:
            if o.action == "close":
                p = o.pos
                if not p.is_open:
                    continue
                px, stale = self._fill_px(self._series(p), i, at_close)
                if not np.isfinite(px):
                    px, stale = p.mark, True
                self._do_close(p, px, ts, o.reason, stale)
            else:
                sp = o.spec
                px, stale = self._fill_px(self._series(sp), i, at_close)
                if not np.isfinite(px) or px <= 0:
                    self.warn("entry skipped: contract had no price")
                    continue
                px = _round_tick(px + sp["side"] * self._slip(px, self._series(sp), i))
                lot, src = rules.lot_size(self.name, sp["expiry"], self.today)
                p = Position(self._next_id, sp["cp"], sp["expiry"], sp["strike"], sp["side"], sp["lots"], lot, src,
                             pd.Timestamp(ts), px, sp["tag"], sp["group"], mark=px,
                             spot_at_entry=float(self.day.spot_o[i]), meta=sp["meta"], stale_fills=int(stale))
                if sp["sl_pct"] is not None:
                    p.sl = _round_tick(px * (1 - sp["side"] * sp["sl_pct"] / 100))
                if sp["target_pct"] is not None:
                    p.target = _round_tick(px * (1 + sp["side"] * sp["target_pct"] / 100))
                p.trail_pct, p.best = sp.get("trail_pct"), px
                self._next_id += 1
                self._charge(p, p.side, px)
                self.positions.append(p)
        self._note_margin()

    def _check_stops(self, i: int) -> None:
        ts = self.day.grid[i]
        for p in list(self.positions):
            if p.sl is None and p.target is None:
                continue
            s = self._series(p)
            if s is None or not np.isfinite(s.h[i]):
                continue
            o, h, l = s.o[i], s.h[i], s.l[i]
            if p.entry_ts == pd.Timestamp(ts):
                o = p.entry_px  # filled at this bar's open; the rest of the bar still counts
            adverse, favourable = (l, h) if p.side > 0 else (h, l)
            if p.sl is not None and (adverse - p.sl) * p.side <= 0:
                px = o if (o - p.sl) * p.side <= 0 else p.sl
                self._do_close(p, px, ts, "stop-loss")
            elif p.target is not None and (favourable - p.target) * p.side >= 0:
                px = o if (o - p.target) * p.side >= 0 else p.target
                # a target is a limit order: no slippage beyond the level
                self._charge(p, -p.side, px)
                self._do_close(p, px, ts, "target", slip=False)

    def _mark(self, i: int) -> None:
        for p in self.positions:
            s = self._series(p)
            if s is not None and np.isfinite(s.c[i]):
                p.mark = float(s.c[i])
                if p.trail_pct:  # tighten only, and only on closed bars
                    p.best = min(p.best, p.mark) if p.side < 0 else max(p.best, p.mark)
                    level = _round_tick(p.best * (1 - p.side * p.trail_pct / 100))
                    p.sl = level if p.sl is None else (min(p.sl, level) if p.side < 0 else max(p.sl, level))

    def _settle_expiring(self) -> None:
        last_print = float(self.day.spot[-1])
        official = rules.final_settlement(self.name, self.today)
        spot = official if official is not None else last_print
        ts = self.day.grid[-1]
        for p in list(self.positions):
            if p.expiry > self.today:
                continue
            if official is None:
                self.warn("expiry settled on the last spot print (no exchange closing value for that day)")
            if p.cp == "FUT":
                px = spot
            else:
                px = max(spot - p.strike, 0.0) if p.cp == "CE" else max(p.strike - spot, 0.0)
            if self.use_costs and p.cp != "FUT":
                p.costs += sum(rules.exercise_charges(p.side, px, p.qty, self.today, self.exchange).values())
            self._do_close(p, px, ts, "expiry settlement", slip=False)


class Strategy:
    """Base class. Override on_bar; optionally on_day_start / on_day_end."""

    params: dict = {}

    def on_day_start(self, ctx: Context) -> None: ...

    def on_bar(self, ctx: Context) -> None: ...

    def on_day_end(self, ctx: Context) -> None: ...


def run(strategy: Strategy, underlying: str, start: date, end: date, slippage_pct: float = 0.5,
        costs: bool = True, max_expiry_days: int = 70, progress=None, fill: dict | None = None,
        track_margin: bool = False, capital: float = 0.0) -> dict:
    """Run a strategy and return {'trades': DataFrame, 'daily': DataFrame, 'warnings': dict}."""
    ctx = Context(underlying, slippage_pct, costs, max_expiry_days, fill, track_margin)
    ctx.capital = capital
    days = [d for d in ctx.days if start <= d <= end]
    daily = []
    prev_equity = 0.0
    for n, d in enumerate(days):
        try:
            day = DayData(underlying, d, max_expiry_days)
        except KeyError:
            ctx.warn("day skipped: no spot data")
            continue
        if day.n < 30:
            ctx.warn("day skipped: fewer than 30 minutes of data")
            continue
        if day.minute_of_day[0] > 9 * 60 + 30 and ctx.exchange != "MCX":  # MCX evening-only sessions are ordinary
            # Muhurat and other special sessions: no new decisions, open positions simply carry
            ctx.warn("special session skipped (did not open at 09:15)")
            continue
        ctx.day, ctx.i = day, 0
        ctx.day_peak_margin = 0.0
        strategy.on_day_start(ctx)
        last = day.n - 1
        for i in range(day.n):
            ctx.i = i
            if ctx._orders:
                ctx._execute(i, at_close=False)
            if ctx.positions:
                ctx._check_stops(i)
                ctx._mark(i)
            strategy.on_bar(ctx)
            if i == last and ctx._orders:
                ctx._execute(i, at_close=True)
        ctx._note_margin()  # overnight positions, marked at the close
        ctx._settle_expiring()
        strategy.on_day_end(ctx)
        net_delta, net_vega = ctx.book_greeks() if ctx.positions else (0.0, 0.0)  # what is carried overnight
        realised_total = sum(p.pnl(p.exit_px) - p.costs for p in ctx.closed)
        open_total = sum(p.pnl() - p.costs for p in ctx.positions)
        equity = realised_total + open_total
        daily.append({"date": pd.Timestamp(d), "pnl": equity - prev_equity, "equity": equity,
                      "open_positions": len(ctx.positions), "spot_close": float(day.spot[-1]),
                      "margin": ctx.day_peak_margin, "net_delta": net_delta, "net_vega": net_vega})
        prev_equity = equity
        if progress and n % 20 == 0:
            progress(n / max(len(days), 1))
    trades = pd.DataFrame([{
        "id": p.id, "group": p.group, "tag": p.tag, "side": "BUY" if p.side > 0 else "SELL", "type": p.cp,
        "expiry": pd.Timestamp(p.expiry), "strike": p.strike, "lots": p.lots, "lot_size": p.lot, "qty": p.qty,
        "entry_time": p.entry_ts, "entry_price": p.entry_px, "exit_time": p.exit_ts,
        "exit_price": p.exit_px if p.exit_px is not None else p.mark,
        "exit_reason": p.exit_reason or "still open at end of test",
        "points": p.points(p.exit_px), "gross_pnl": p.pnl(p.exit_px), "costs": p.costs,
        "net_pnl": p.pnl(p.exit_px) - p.costs, "spot_at_entry": p.spot_at_entry,
        "stale_fills": p.stale_fills, "lot_source": p.lot_source,
    } for p in ctx.closed + ctx.positions])
    if len(trades):
        trades = trades.sort_values("entry_time").reset_index(drop=True)
    return {"trades": trades, "daily": pd.DataFrame(daily), "warnings": dict(ctx.warnings)}
