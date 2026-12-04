"""A strategy described by a spec (dict / YAML) rather than code.

Covers timed multi-leg entries with optional indicator conditions, strike selection
by ATM offset / premium / delta / % OTM, per-leg stop, target and trailing stop,
re-entry after a stop, moving the surviving legs' stop to cost, an overall rupee
stop/target, sizing by fixed lots / margin / risk, and intraday, positional or
rolling holds. Every field beyond the basics is optional and off by default.
"""
from __future__ import annotations

import math

from fnolab.backtest.engine import Context, Strategy
from fnolab.reference import margin as margin_model
from fnolab.reference import rules

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
OPS = {"above": lambda a, b: a > b, "below": lambda a, b: a < b}
INDICATORS = ["spot", "vwap", "sma:20", "ema:20", "orb_high:15", "orb_low:15", "prev_close", "day_open",
              "vix", "gap_pct", "day_change_pct"]

DEFAULT_SPEC = {
    "name": "Short straddle 09:20",
    "underlying": "NIFTY",
    "start": "2024-01-01",
    "end": "2026-12-31",
    "capital": 250000,
    "slippage_pct": 0.5,
    "costs": True,
    "fill": {"model": "flat", "min_ticks": 1},
    "entry": {"time": "09:20", "weekdays": WEEKDAYS[:5], "dte": None, "until": None, "conditions": [],
              "skip_event_days": False},
    "exit": {"hold": "intraday", "time": "15:15", "dte": 0},
    "legs": [
        {"side": "SELL", "type": "CE", "expiry": "weekly", "strike": {"by": "atm", "value": 0}, "lots": 1,
         "sl_pct": 25, "target_pct": None, "trail_pct": None, "reentries": 0},
        {"side": "SELL", "type": "PE", "expiry": "weekly", "strike": {"by": "atm", "value": 0}, "lots": 1,
         "sl_pct": 25, "target_pct": None, "trail_pct": None, "reentries": 0},
    ],
    "overall": {"sl_rupees": None, "target_rupees": None, "move_sl_to_cost": False},
    "sizing": {"mode": "fixed", "fraction": 0.8, "rupees": 5000},
}


class Declarative(Strategy):
    def __init__(self, spec: dict):
        self.spec = spec
        self.entry = spec.get("entry", {})
        self.exit = spec.get("exit", {})
        self.legs = spec["legs"]
        self.overall = spec.get("overall") or {}
        self.sizing = spec.get("sizing") or {}
        self.conditions = self.entry.get("conditions") or []
        self.group = 0
        self.active = False
        self.done_today = False
        self.seen_closed = 0
        self.mult = 1
        self.reentries_used: dict[int, int] = {}

    # -- leg selection
    def _pick(self, ctx: Context, k: int, min_dte: int | None = None) -> dict | None:
        leg = self.legs[k]
        rule = leg.get("expiry", "weekly")
        expiry = ctx.expiry(rule) if min_dte is None else ctx.expiry_after(rule, min_dte)
        if expiry is None:
            ctx.warn("entry skipped: no expiry available")
            return None
        cp, strike = leg["type"], 0
        if cp != "FUT":
            r = leg.get("strike") or {"by": "atm", "value": 0}
            strike = ctx.select_strike(expiry, cp, r.get("by", "atm"), r.get("value", 0))
            if strike is None:
                ctx.warn("entry skipped: no strike matched the rule")
                return None
        px = ctx.price(expiry, strike, cp)
        return {"k": k, "leg": leg, "expiry": expiry, "strike": strike, "cp": cp, "price": px,
                "side": 1 if leg["side"].upper() == "BUY" else -1,
                "lot": rules.lot_size(ctx.name, expiry, ctx.today)[0]}

    def _open(self, ctx: Context, pick: dict) -> None:
        leg = pick["leg"]
        ctx.open(leg["side"], pick["cp"], pick["expiry"], pick["strike"], int(leg.get("lots", 1)) * self.mult,
                 leg.get("sl_pct"), leg.get("target_pct"), tag=f"leg{pick['k'] + 1}", group=self.group,
                 trail_pct=leg.get("trail_pct"), leg=pick["k"])

    def _multiplier(self, ctx: Context, picks: list[dict]) -> int:
        """How many times to repeat the structure. 0 means it cannot be afforded: skip."""
        mode = self.sizing.get("mode", "fixed")
        if mode == "fixed":
            return 1
        if mode == "margin":
            legs = [{"cp": p["cp"], "strike": p["strike"], "side": p["side"], "qty": p["lot"] * int(p["leg"].get("lots", 1)),
                     "price": p["price"], "t_years": ctx.time_to_expiry(p["expiry"]), "expiry": p["expiry"]} for p in picks]
            need = margin_model.estimate(legs, ctx.spot, ctx.margin_kind, ctx.name, ctx.today)["total"]
            if need <= 0:  # long-only: the premium is the outlay
                need = sum(p["price"] * p["lot"] * int(p["leg"].get("lots", 1)) for p in picks)
            budget = float(self.spec.get("capital", 0)) * float(self.sizing.get("fraction", 0.8))
            return int(budget // need) if need > 0 else 0
        if mode == "risk":
            risk = sum(p["price"] * float(p["leg"]["sl_pct"]) / 100 * p["lot"] * int(p["leg"].get("lots", 1))
                       for p in picks if p["leg"].get("sl_pct"))
            if risk <= 0:
                ctx.warn("risk sizing needs a stop-loss on at least one leg; used 1x")
                return 1
            return int(float(self.sizing.get("rupees", 0)) // risk)
        raise ValueError(f"unknown sizing mode {mode!r}")

    def _enter(self, ctx: Context, min_dte: int | None = None, resize: bool = True) -> bool:
        picks = [self._pick(ctx, k, min_dte) for k in range(len(self.legs))]
        if any(p is None or not math.isfinite(p["price"]) for p in picks):
            if all(p is not None for p in picks):
                ctx.warn("entry skipped: a leg had no price yet")
            return False  # never enter a partial structure
        if resize:
            self.mult = self._multiplier(ctx, picks)
            if self.mult < 1:
                ctx.warn("entry skipped: sizing rule allowed zero lots")
                return False
        for p in picks:
            self._open(ctx, p)
        return True

    # -- gates
    def _entry_allowed(self, ctx: Context) -> bool:
        wd = self.entry.get("weekdays")
        if wd and WEEKDAYS[ctx.today.weekday()] not in wd:
            return False
        if self.entry.get("skip_event_days") and ctx.today in rules.events():
            return False
        dte = self.entry.get("dte")
        if dte is not None and dte != []:
            ex = ctx.expiry(self.legs[0].get("expiry", "weekly"))
            allowed = dte if isinstance(dte, list) else [dte]
            if ex is None or ctx.dte(ex) not in allowed:
                return False
        return True

    def _conditions_met(self, ctx: Context) -> bool:
        for c in self.conditions:
            a, b = ctx.value(c.get("left", "spot")), ctx.value(c.get("right", 0))
            if not (math.isfinite(a) and math.isfinite(b)):
                # e.g. VIX before the daily data starts, or an opening range not yet complete
                if id(c) not in self._nan_today:
                    self._nan_today.add(id(c))
                    ctx.warn(f"condition could not be evaluated ({c.get('left', 'spot')} {c.get('op', 'above')} {c.get('right', 0)}); no entry while it has no value")
                return False
            if not OPS[c.get("op", "above")](a, b):
                return False
        return True

    def _exit_due_today(self, ctx: Context) -> bool:
        hold = self.exit.get("hold", "intraday")
        if hold == "intraday":
            return True
        if hold in ("expiry", "roll") or not ctx.positions:
            return False
        nearest = min(p.expiry for p in ctx.positions)
        return ctx.dte(nearest) <= int(self.exit.get("dte", 0))

    # -- hooks
    def on_day_start(self, ctx: Context) -> None:
        self.done_today = False
        self._nan_today: set = set()
        etime = self.entry.get("time", "09:20")
        self.entry_bar = max(ctx.bar(etime) - 1, 0)
        until = self.entry.get("until")
        self.last_entry_bar = ctx.bar(until) - 1 if until and self.conditions else self.entry_bar
        self.exit_bar = ctx.bar(self.exit.get("time", "15:15")) - 1
        self.entry_ok = self._entry_allowed(ctx) and ctx.day.covers(etime)
        self.intraday = self.exit.get("hold", "intraday") == "intraday"
        if self.intraday:
            self.last_entry_bar = min(self.last_entry_bar, self.exit_bar - 1)
            if self.entry_ok and not (ctx.day.covers(self.exit.get("time", "15:15")) and self.exit_bar > self.entry_bar):
                self.entry_ok = False  # shortened session: the exit time never arrives
                ctx.warn("entry skipped: session does not reach the exit time")
        if self.active and not ctx.positions:
            self.active = False

    def on_bar(self, ctx: Context) -> None:
        i = ctx.i
        if not self.active:
            if (self.entry_ok and not self.done_today and not ctx.positions
                    and self.entry_bar <= i <= self.last_entry_bar and self._conditions_met(ctx)):
                self.group += 1
                self.reentries_used = {}
                self.seen_closed = len(ctx.closed)
                self.active = self._enter(ctx)
                self.done_today = True
            elif i == self.last_entry_bar:
                self.done_today = True
            return

        # legs closed since the last bar
        newly = ctx.closed[self.seen_closed:]
        self.seen_closed = len(ctx.closed)
        stopped = [p for p in newly if p.group == self.group and p.exit_reason == "stop-loss"]
        before_exit = i < self.exit_bar or not self._exit_due_today(ctx)
        for p in stopped:
            k = p.meta.get("leg", 0)
            if self.overall.get("move_sl_to_cost"):
                for q in ctx.positions:
                    if q.group == self.group:
                        q.sl = q.entry_px
            used = self.reentries_used.get(k, 0)
            if before_exit and used < int(self.legs[k].get("reentries") or 0):
                self.reentries_used[k] = used + 1
                pick = self._pick(ctx, k)
                if pick is not None:
                    self._open(ctx, pick)

        # overall stop / target on the whole structure, measured on bar closes
        sl, tgt = self.overall.get("sl_rupees"), self.overall.get("target_rupees")
        if (sl or tgt) and ctx.positions:
            pnl = sum(p.pnl(p.exit_px) for p in ctx.closed if p.group == self.group) + ctx.open_pnl
            if sl and pnl <= -abs(sl) * self.mult:
                ctx._orders.clear()
                ctx.close_all("overall stop-loss")
                self.reentries_used = {k: 10**9 for k in range(len(self.legs))}
            elif tgt and pnl >= abs(tgt) * self.mult:
                ctx._orders.clear()
                ctx.close_all("overall target")
                self.reentries_used = {k: 10**9 for k in range(len(self.legs))}

        if i == self.exit_bar and self._exit_due_today(ctx):
            ctx._orders.clear()
            ctx.close_all("time exit")
        elif (i == self.exit_bar and self.exit.get("hold") == "roll" and ctx.positions and not ctx._orders
              and ctx.dte(min(p.expiry for p in ctx.positions)) <= int(self.exit.get("dte", 0))):
            # roll: close everything and re-sell the same structure in the next expiry, same size
            ctx.close_all("rolled")
            if not self._enter(ctx, min_dte=int(self.exit.get("dte", 0)), resize=False):
                ctx.warn("roll could not re-enter; position closed")
        elif self.intraday and i == ctx.day.n - 1 and ctx.positions:
            ctx._orders.clear()
            ctx.close_all("session ended early")  # an intraday strategy never carries overnight

        if not ctx.positions and not ctx._orders:
            self.active = False
