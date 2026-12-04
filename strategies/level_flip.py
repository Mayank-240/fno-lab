"""Level-flip option selling, ported from ~/Desktop/back test/backtest10.py.

  * Reference level X = spot at start_time (first bar of the day by default).
  * Spot falls `step` points below X -> sell the ATM call.
    Spot rises `step` points above X -> sell the ATM put.
  * A position entered with spot at L is managed on SPOT, not on the option price:
        short call: spot <= L - step -> close, sell a fresh ATM call (target)
                    spot >= L + step -> close, sell the ATM put      (stop)
        short put:  mirror image.
  * intraday=True  (backtest10): square off at exit_time every day, start afresh next day.
    intraday=False (backtest8):  carry overnight; square off at exit_time on expiry day only.
  * ATM is taken off the synthetic future (strike_by: atm_forward), as in the script.

Differences from the original script, on purpose:
  * Orders fill at the NEXT bar's open, not the signal bar's close.
  * Slippage and costs apply (set slippage_pct: 0 and costs: false to compare like for like).
"""
from __future__ import annotations

from fnolab.backtest.engine import Context, Strategy

DEFAULTS = {"step": 100, "start_time": "09:16", "exit_time": "15:00", "intraday": True,
            "strike_by": "atm_forward", "strike_value": 0, "lots": 1}


class LevelFlip(Strategy):
    def __init__(self, params: dict):
        self.p = {**DEFAULTS, **params}
        self.ref = None      # X, while flat
        self.level = None    # L, while in a position
        self.kind = None     # "CE" or "PE" currently sold
        self.group = 0

    def _flat(self) -> None:
        self.ref = self.level = self.kind = None

    def _sell(self, ctx: Context, cp: str) -> None:
        expiry = ctx.expiry("weekly")
        strike = ctx.select_strike(expiry, cp, self.p["strike_by"], self.p["strike_value"]) if expiry else None
        if strike is None:
            ctx.warn("entry skipped: no strike matched")
            self._flat()
            return
        self.group += 1
        ctx.open("SELL", cp, expiry, strike, self.p["lots"], tag=f"short {cp}", group=self.group)
        self.kind, self.level, self.ref = cp, ctx.spot, None

    def on_day_start(self, ctx: Context) -> None:
        self.start_bar = ctx.bar(self.p["start_time"]) - 1
        self.exit_bar = ctx.bar(self.p["exit_time"]) - 1
        if self.p["intraday"]:
            self._flat()
        elif self.kind and not ctx.positions:  # position vanished (e.g. settled): start over
            self._flat()

    def on_bar(self, ctx: Context) -> None:
        i, step, spot = ctx.i, self.p["step"], ctx.spot
        squares_off_today = self.p["intraday"] or any(p.expiry == ctx.today for p in ctx.positions) \
            or (not ctx.positions and ctx.expiry("weekly") == ctx.today)
        if i < self.start_bar or (squares_off_today and i > self.exit_bar):
            return
        last_bar = self.p["intraday"] and i == ctx.day.n - 1  # shortened session
        if (squares_off_today and i == self.exit_bar) or last_bar:
            ctx._orders.clear()
            ctx.close_all("time exit")
            self._flat()
            return
        if ctx._orders:  # an entry or exit is already waiting for the next bar
            return
        if self.kind is None:
            if self.ref is None:
                self.ref = spot
            elif spot <= self.ref - step:
                self._sell(ctx, "CE")
            elif spot >= self.ref + step:
                self._sell(ctx, "PE")
            return
        up, down = spot >= self.level + step, spot <= self.level - step
        if up or down:
            favourable = down if self.kind == "CE" else up
            ctx.close_all("target (spot)" if favourable else "stop (spot)")
            self._sell(ctx, "PE" if up else "CE")


def build(params: dict) -> Strategy:
    return LevelFlip(params)
