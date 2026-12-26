"""Re-scoring layer: re-examines the STORED template trades, labels and model results more strictly, without changing
any of them. Read-only by construction: it never logs a trial, never re-runs a backtest, never writes to the registry,
model_results.json, the labels file or labels_parts. Its only output is data/ml/rescore.json.

Holdout: every read is cut to ml.DEV_START..ml.DEV_END (2018-01-01..2025-12-31) by `_load_*`, which call
registry.check_slice and assert nothing later survived. Days-to-expiry for trades expiring in 2026 count weekdays past
the last stored session instead of opening any 2026 data.

PRE-DECLARED CONSTANTS (written before any of the numbers they produce were computed; each with its reason)
-----------------------------------------------------------------------------------------------------------
Disclosure: during orientation, before this list was written, the author saw the strangle's yearly median stored margin
(2018-2025), the 14 trial Sharpes in the registry, and the OOS prediction date range. No P&L figure of this layer had
been computed.

  FLAT_SLIP_PCT = 0.5          the engine's flat slippage, from labels._spec (slippage_pct 0.5, fill model 'flat')
  COST_MULTS = (1, 2, 3)       multiples asked for; charges and slippage scaled together
  TICK = 0.05                  NSE option tick (engine.TICK)
  TICK_FLOOR_TICKS = 1         a market order cannot cross for less than one tick; same as the engine's min_ticks default
  TICK_FLOOR_PCT = 0.5         same % as the flat model, so the tick-floor model differs from it ONLY by the floor
  OOS_START = 2021-02-23       first out-of-sample date in model_results.json (walk-forward predictions)
  EARLY_END = 2021-02-22       the day before OOS_START: everything the walk-forward never scored
  MARGIN_CAP = 250_000         the account size the question is about
  EXPIRY_ADDON_PCT = 2.0, EXPIRY_ADDON_FROM = 2024-11-20
                               NSE extra ELM on short index options on expiry day (circular of 21 Oct 2024)
  WORST_N = 10                 worst days listed per template
  CRASH_TEMPLATES              short_strangle, short_straddle (asked for)
  CRASH_PROB = 0.10            per simulated year: two market-wide crash episodes (2008, 2020) in roughly twenty years
                               of NIFTY history
  CRASH_DAYS = 5               the template's 5 worst 2020 daily losses, injected as one contiguous block: about one
                               trading week of extreme days, the order of the count of very large NIFTY moves in March 2020
  YEAR_DAYS = 252              trading days per simulated year
  CRASH_REPS = 5000            simulated years per variant
  FW_REPS = 2000               bootstrap replications for SPA / StepM
  BLOCK = n^(1/3)              stationary-bootstrap mean block, the rule already used in backtest/robust.py
  SEED = 7                     one seed, never changed after seeing a result
  ALPHAS = (0.05, 0.10)        family-wise levels asked for
  NW lags = floor(4 (n/100)^(2/9))  Newey-West (1994) automatic rule, not chosen by looking at data
  MINTRL_ALPHA = 0.05          one-sided 95% confidence for the minimum track record length
  TOP_K = 3                    'top entries' for the deflated Sharpe = 3 highest OOS annualised Sharpe among candidates
  DSR N variants               raw = registry trial count (15 incl. one trial with no Sharpe); effective = rho+(1-rho)M
                               with M = number of candidate series and rho = their average pairwise correlation
                               clipped to [0, 1]; families = number of registry families that reported a Sharpe (a
                               family with no Sharpe could not have been picked on Sharpe)
  DSR variance                 sample variance (ddof=1) of every registry Sharpe; alternative: short_premium family only
  DSR uses the iid PSR (no Newey-West), the same convention as models.deflated, so the figures are comparable
  PRIOR_MEAN = 0.68, PRIOR_SD = 0.5, PRIOR_SENS = (0.4, 1.0)
                               annualised Sharpe prior from ONE secondary source on index put-writing (unverified)
  SHRINK se                    Newey-West-scaled standard error of the annualised Sharpe (evalx.sharpe_se_annual)
  GATE_COST_MULT = 2           gate: OOS net P&L at 2x charges AND 2x flat slippage must be > 0
  GATE_MAX_INFEASIBLE = 0.25   gate: stored margin > MARGIN_CAP on at most 25% of traded days
  GATE_MARGIN_PERIOD = 'full'  the 25% is measured over ALL stored ok & traded days 2018-2025 (the plain reading of
                               'traded days'); the OOS share is reported next to it but does not decide the gate
  GATE_MARGIN_VARIANT = 'stored'  the stored estimate, which already contains the expiry-day add-on from 2024-11-20

ADDENDUM 2026-12-24 (after the first build; no constant changed): the registry is read as it stands at build time.
Other modules (ml/holds.py, ml/replicate.py) logged trials 16-20 shortly before the first real build, so the 'raw'
count became 20 and the families reporting a Sharpe became 7; the '(15 ...)' above describes the registry when the
constants were written. rescore.json records the trial ids it read.

Population: sessions that are ok AND traded (labels.wide's population), everywhere.

How slippage is separated (engine.Context._slip/_execute/_do_close, fill model 'flat'):
  entry fill F = round_tick(R (1 + side s)), exit fill F = max(round_tick(R (1 - side s)), 0.05), s = 0.005,
  side +1 BUY / -1 SELL, R = the raw bar price (always on the 0.05 grid). Stop exits are slipped; expiry settlement and
  targets are not. R is recovered by inverting the rule on the tick grid. For a stop that did not gap, R is the stop
  level itself, round_tick(entry_fill (1 - side sl_pct/100)), which is checked first. Where rounding maps two raw prices
  to the same fill (premiums below about Rs 10 on the side where the multiplier is < 1) the inverse is ambiguous by one
  tick; the raw price nearest F/(1 +/- s) is used and the number of ambiguous fills is reported.
  slippage (Rs) = qty x (|F_entry - R_entry| + |F_exit - R_exit|), which includes the engine's tick rounding.
  gross before slippage = stored gross + slippage. net(k) = gross_pre - k slippage - k charges, so net(1) is the
  stored net exactly. Limits: charges are not recomputed on shifted premiums (STT etc. move slightly), and the stop
  path is held fixed (a different entry fill would move the stop level; that would need a re-run, i.e. a new trial).
  Break-even slippage % (charges at 1x) uses the linear model slippage(p) = p/100 x sum(R x qty over slipped sides),
  no rounding: p* = 100 (gross_pre - charges) / sum(R qty). Negative p* means the template loses at zero slippage.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import date

import numpy as np
import pandas as pd

from fnolab import ml
from fnolab.ml import evalx, labels, registry

# ---------------------------------------------------------------- pre-declared constants (see header)
FLAT_SLIP_PCT = 0.5
COST_MULTS = (1, 2, 3)
TICK = 0.05
TICK_FLOOR_TICKS = 1
TICK_FLOOR_PCT = 0.5
OOS_START = date(2021, 2, 23)
EARLY_END = date(2021, 2, 22)
MARGIN_CAP = 250_000.0
EXPIRY_ADDON_PCT = 2.0
EXPIRY_ADDON_FROM = date(2024, 11, 20)
WORST_N = 10
CRASH_TEMPLATES = ("short_strangle", "short_straddle")
CRASH_PROB = 0.10
CRASH_DAYS = 5
YEAR_DAYS = 252
CRASH_REPS = 5000
FW_REPS = 2000
SEED = 7
ALPHAS = (0.05, 0.10)
MINTRL_ALPHA = 0.05
TOP_K = 3
PRIOR_MEAN, PRIOR_SD, PRIOR_SENS = 0.68, 0.5, (0.4, 1.0)
GATE_TEMPLATE = "short_strangle"
GATE_COST_MULT = 2
GATE_MAX_INFEASIBLE = 0.25
GATE_MARGIN_PERIOD = "full"
GATE_MARGIN_VARIANT = "stored"
DTE_BUCKETS = ("0", "1", "2", "3", "4+")

NOTES = {
    "slippage": "Reconstructed by inverting the engine's flat fill rule on the 0.05 tick grid (entry F = round_tick(R(1+side*0.005)), "
                "slipped exit F = max(round_tick(R(1-side*0.005)), 0.05); non-gapped stops use the stop level). Exact for every fill "
                "(forward rule reproduces the stored price) except that where rounding maps two raw prices to one fill the raw "
                "price is ambiguous by one tick ('ambiguous_fills'). Net at 1x equals the stored net by construction.",
    "cost_limits": "Charges are not recomputed on the slipped/shifted premiums, the stop path is held fixed (a different entry "
                   "fill would move stop levels), and tick-floor k x rows scale both the floor/percentage and the charges by k.",
    "margin": "Approximate SPAN-style estimate; the stored value already includes the 2% expiry-day add-on from 2024-11-20; "
              "'without_addon' strips an approximate estimate of it.",
    "prior": "Shrinkage prior mean 0.68 (sd 0.5) on the annualised Sharpe comes from a single secondary source on index "
             "put-writing and is unverified; 0.4 and 1.0 are shown for sensitivity.",
    "min_trl": "min_trl_days None means infinite (the series' Sharpe is not above the benchmark).",
    "familywise": "SPA/StepM run on the stored 1x-cost OOS series; entries flagged hindsight=True were chosen after seeing "
                  "another rule's result.",
    "crash": "Per-unit P&L x the last stored lot size (ref_lot); the CRASH_DAYS worst 2020 per-unit days are written over a "
             "random contiguous block in a CRASH_PROB share of simulated years.",
}

START, END = ml.DEV_START, ml.DEV_END
_END_TS = pd.Timestamp(END)


def path():
    return ml.ML_DIR / "rescore.json"


def results() -> dict | None:
    p = path()
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------- read-only loaders (holdout-safe)


def registry_readonly() -> dict | None:
    """Trial count, families and Sharpes through a read-only SQLite connection (registry._con would create files)."""
    p = registry.db_path()
    if not p.exists():
        return None
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT id, family, name, metrics FROM trials ORDER BY id").fetchall()
    finally:
        con.close()
    out = []
    for i, fam, name, m in rows:
        v = json.loads(m).get("sharpe_daily")
        out.append({"id": i, "family": fam, "name": name,
                    "sharpe_daily": float(v) if v is not None and np.isfinite(v) else None})
    return {"count": len(out), "trials": out}


def _cut(df: pd.DataFrame, col: str) -> pd.DataFrame:
    registry.check_slice(START, END, "re-score")
    s = pd.to_datetime(df[col])
    out = df[(s >= pd.Timestamp(START)) & (s <= _END_TS + pd.Timedelta(hours=23, minutes=59))].copy()
    assert pd.to_datetime(out[col]).max() <= _END_TS + pd.Timedelta(days=1), "holdout leak"
    return out


def load_labels() -> pd.DataFrame:
    t = labels.table()
    t = _cut(t, "d")
    t["d"] = pd.to_datetime(t["d"]).astype("datetime64[ns]")
    return t


def load_trades(key: str) -> pd.DataFrame:
    tr = labels.parts(key)
    if not len(tr):
        return tr
    tr = _cut(tr, "entry_time")
    tr["d"] = tr["entry_time"].dt.normalize().astype("datetime64[ns]")
    tr["expiry"] = pd.to_datetime(tr["expiry"]).astype("datetime64[ns]")
    return tr.reset_index(drop=True)


def load_predictions(res: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for k, t in res["templates"].items():
        p = pd.DataFrame(t["evaluation"].get("predictions") or [])
        if not len(p):
            continue
        p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
        p = _cut(p, "date")
        out[k] = p.sort_values("date").reset_index(drop=True)
    return out


# ---------------------------------------------------------------- slippage reconstruction


def _round_tick(x):
    return np.round(np.round(np.asarray(x, float) / TICK) * TICK, 2)


def _invert(F: np.ndarray, mult: np.ndarray, floor: bool) -> tuple[np.ndarray, np.ndarray]:
    """Raw prices R on the tick grid with round_tick(R mult) (max'd with one tick if floor) == F. Returns (R, ambiguous)."""
    F = np.asarray(F, float)
    guess = F / mult
    base = np.round(guess / TICK)
    best = np.full(len(F), np.nan)
    nvalid = np.zeros(len(F), int)
    bestdist = np.full(len(F), np.inf)
    for off in range(-3, 4):
        c = np.round((base + off) * TICK, 2)
        f = _round_tick(c * mult)
        if floor:
            f = np.maximum(f, TICK)
        ok = (np.abs(f - F) < 1e-6) & (c > 0)
        nvalid += ok
        dist = np.abs(c - guess)
        take = ok & (dist < bestdist)
        best = np.where(take, c, best)
        bestdist = np.where(take, dist, bestdist)
    miss = np.isnan(best)
    best = np.where(miss, guess, best)
    return best, (nvalid > 1) | miss


def reconstruct(trades: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per leg: raw entry/exit prices, slippage per unit on each side, slippage rupees, and the tick-floor model's
    per-unit slippage at 1x. See the module header for the rule."""
    s = FLAT_SLIP_PCT / 100
    tr = trades.copy()
    side = np.where(tr["side"] == "BUY", 1.0, -1.0)
    Fe, Fx = tr["entry_price"].to_numpy(float), tr["exit_price"].to_numpy(float)
    Re, amb_e = _invert(Fe, 1 + side * s, floor=False)
    Rx, amb_x = _invert(Fx, 1 - side * s, floor=True)
    # a stop that did not gap filled from the stop level itself
    legs = labels.TEMPLATES[key]["spec"]["legs"]
    slpct = tr["tag"].map(lambda g: legs[int(str(g).replace("leg", "")) - 1].get("sl_pct") if str(g).startswith("leg") else None)
    slpct = pd.to_numeric(slpct, errors="coerce").to_numpy(float)
    is_stop = (tr["exit_reason"] == "stop-loss").to_numpy() & np.isfinite(slpct)
    sl = _round_tick(Fe * (1 - side * np.nan_to_num(slpct) / 100))
    sl_fill = np.maximum(_round_tick(sl * (1 - side * s)), TICK)
    exact_stop = is_stop & (np.abs(sl_fill - Fx) < 1e-6)
    Rx = np.where(exact_stop, sl, Rx)
    amb_x = np.where(exact_stop, False, amb_x)
    slipped_x = ~tr["exit_reason"].isin(["expiry settlement", "target", "still open at end of test"]).to_numpy()
    Rx = np.where(slipped_x, Rx, Fx)
    amb_x = amb_x & slipped_x
    qty = tr["qty"].to_numpy(float)
    se = np.abs(Fe - Re)
    sx = np.where(slipped_x, np.abs(Fx - Rx), 0.0)
    tr["raw_entry"], tr["raw_exit"] = Re, Rx
    tr["slip_unit_entry"], tr["slip_unit_exit"] = se, sx
    tr["slippage"] = qty * (se + sx)
    tr["slip_base"] = qty * (Re + np.where(slipped_x, Rx, 0.0))          # sum(R qty) over slipped sides
    floor = TICK_FLOOR_TICKS * TICK
    tf_e = np.maximum(floor, TICK_FLOOR_PCT / 100 * Re)
    tf_x = np.where(slipped_x, np.maximum(floor, TICK_FLOOR_PCT / 100 * Rx), 0.0)
    tr["tf_unit_entry"], tr["tf_unit_exit"] = tf_e, tf_x
    tr["slippage_tf"] = qty * (tf_e + tf_x)
    tr["ambiguous_fills"] = amb_e.astype(int) + amb_x.astype(int)
    tr["gross_pre"] = tr["gross_pnl"] + tr["slippage"]
    return tr


# ---------------------------------------------------------------- helpers


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (pd.Timestamp, date)):
        return str(pd.Timestamp(o).date())
    return o


def _windows(days: pd.Series) -> dict[str, np.ndarray]:
    """Boolean masks: full, oos, early, and each calendar year."""
    d = pd.to_datetime(days)
    out = {"full": np.ones(len(d), bool),
           "oos": (d >= pd.Timestamp(OOS_START)).to_numpy() & (d <= _END_TS).to_numpy(),
           "early": (d <= pd.Timestamp(EARLY_END)).to_numpy()}
    for y in sorted(d.dt.year.unique()):
        out[str(y)] = (d.dt.year == y).to_numpy()
    return out


# ---------------------------------------------------------------- 1. costs


def cost_block(day: pd.DataFrame) -> dict:
    """day: one row per ok & traded session with summed leg columns."""
    out = {}
    for w, m in _windows(day["d"]).items():
        g = day[m]
        gross, charges, slip = float(g["gross"].sum()), float(g["costs"].sum()), float(g["slippage"].sum())
        pre = gross + slip
        base = float(g["slip_base"].sum())
        tf = float(g["slippage_tf"].sum())
        be = 100 * (pre - charges) / base if base > 0 else float("nan")
        out[w] = {"days": int(len(g)), "gross_stored": gross, "gross_before_slippage": pre, "charges": charges,
                  "slippage": slip, "slippage_linear_0p5": base * FLAT_SLIP_PCT / 100, "net_stored": float(g["pnl"].sum()),
                  "net_flat": {f"{k}x": pre - k * (slip + charges) for k in COST_MULTS},
                  "net_tick_floor": {f"{k}x": pre - k * (tf + charges) for k in COST_MULTS},
                  "slippage_tick_floor_1x": tf,
                  "breakeven_slippage_pct": be, "loses_at_zero_slippage": bool(pre - charges <= 0),
                  "ambiguous_fills": int(g["ambiguous_fills"].sum())}
    return out


# ---------------------------------------------------------------- 2. per unit


def per_unit_block(day: pd.DataFrame) -> dict:
    out = {}
    for w, m in _windows(day["d"]).items():
        g = day[m]
        out[w] = {"days": int(len(g)), "net_rupees": float(g["pnl"].sum()),
                  "lot_sizes": sorted(int(v) for v in g["lot"].unique()),
                  "net_points_per_unit": float(g["pnl_unit"].sum()),
                  "mean_points_per_unit_day": float(g["pnl_unit"].mean()) if len(g) else None,
                  "net_pct_notional_sum": float(g["pct_notional"].sum()),
                  "mean_bps_notional_day": float(g["pct_notional"].mean() * 100) if len(g) else None}
    return out


# ---------------------------------------------------------------- 3. margin


def margin_block(day: pd.DataFrame) -> dict:
    out = {"model": "APPROXIMATE: SPAN-style scan + exposure re-created with Black-76 (reference/margin.py), "
                    "peak over the fill bars of the day (effectively at entry); intraday rises are not captured.",
           "addon_note": "margin.py already applies the 2% expiry-day ELM from 2024-11-20 (legs carry their expiry), and "
                         "the labels parts were built after margin.yaml gained it, so the STORED margin includes the add-on. "
                         "'without_addon' strips an estimate of it (2% x spot at entry x short qty expiring that day), "
                         "approximate because the peak bar's spot may differ. Adding 2% again would double-count."}
    d = pd.to_datetime(day["d"])
    post = d >= pd.Timestamp(EXPIRY_ADDON_FROM)
    diag = {}
    for nm, m in (("pre_cutover", ~post), ("post_cutover", post)):
        g = day[m]
        diag[nm] = {"median_margin_expiry_day": float(g.loc[g["is_expiry"], "margin"].median()) if g["is_expiry"].any() else None,
                    "median_margin_other_day": float(g.loc[~g["is_expiry"], "margin"].median()) if (~g["is_expiry"]).any() else None,
                    "median_addon_estimate_expiry_day": float(g.loc[g["is_expiry"], "addon_est"].median()) if g["is_expiry"].any() else None}
    out["addon_diagnostic"] = diag
    for w, m in _windows(day["d"]).items():
        g = day[m]
        if not len(g):
            continue
        inf_s = g["margin"] > MARGIN_CAP
        inf_x = g["margin_ex_addon"] > MARGIN_CAP
        out[w] = {"days": int(len(g)), "infeasible_share_stored": float(inf_s.mean()),
                  "infeasible_share_without_addon": float(inf_x.mean()),
                  "median_margin": float(g["margin"].median()), "max_margin": float(g["margin"].max()),
                  "net_feasible_days_diagnostic": float(g.loc[~inf_s, "pnl"].sum()),
                  "net_infeasible_days": float(g.loc[inf_s, "pnl"].sum())}
    return out


# ---------------------------------------------------------------- 4. early period and stress


def early_block(day: pd.DataFrame) -> dict:
    d = pd.to_datetime(day["d"])
    e = day[d <= pd.Timestamp(EARLY_END)]
    ed = pd.to_datetime(e["d"])
    by_year = {str(y): {"days": int(len(g)), "net": float(g["pnl"].sum()), "net_points_per_unit": float(g["pnl_unit"].sum())}
               for y, g in e.groupby(ed.dt.year)}
    mar = e[(ed.dt.year == 2020) & (ed.dt.month == 3)]
    worst = day.nsmallest(WORST_N, "pnl")
    return {"window": [str(START), str(EARLY_END)], "net": float(e["pnl"].sum()), "by_year": by_year,
            "march_2020": {"days": int(len(mar)), "net": float(mar["pnl"].sum()),
                           "net_points_per_unit": float(mar["pnl_unit"].sum()), "worst_day": float(mar["pnl"].min()) if len(mar) else None},
            "worst_days": [{"d": str(r.d.date()), "pnl": float(r.pnl), "points_per_unit": float(r.pnl_unit), "lot": int(r.lot)}
                           for r in worst.itertuples()]}


def crash_bootstrap(day: pd.DataFrame, ref_lot: int, reps: int = CRASH_REPS, seed: int = SEED) -> dict:
    """OOS per-unit daily P&L x ref_lot, stationary-bootstrapped into YEAR_DAYS-day years; with probability CRASH_PROB a
    year has the template's CRASH_DAYS worst 2020 days (per unit x ref_lot, chronological) written over a random block."""
    d = pd.to_datetime(day["d"])
    oos = day[(d >= pd.Timestamp(OOS_START))].sort_values("d")
    x = oos["pnl_unit"].to_numpy(float) * ref_lot
    y20 = day[d.dt.year == 2020]
    crash = y20.nsmallest(CRASH_DAYS, "pnl_unit").sort_values("d")
    cx = crash["pnl_unit"].to_numpy(float) * ref_lot
    rng = np.random.default_rng(seed)
    idx = evalx.stationary_indices(len(x), reps, evalx.default_block(len(x)), rng, length=YEAR_DAYS)
    base = x[idx]
    inj = base.copy()
    hit = rng.random(reps) < CRASH_PROB
    pos = rng.integers(0, YEAR_DAYS - CRASH_DAYS + 1, size=reps)
    for r in np.flatnonzero(hit):
        inj[r, pos[r]:pos[r] + CRASH_DAYS] = cx

    def summ(p):
        ann = p.sum(axis=1)
        eq = np.cumsum(p, axis=1)
        dd = (eq - np.maximum(np.maximum.accumulate(eq, axis=1), 0)).min(axis=1)
        q = lambda v: {f"p{k}": float(np.percentile(v, k)) for k in (1, 5, 50, 95)}
        return {"annual_pnl": {**q(ann), "mean": float(ann.mean()), "prob_loss": float((ann <= 0).mean())},
                "max_drawdown": q(dd)}

    return {"ref_lot": int(ref_lot), "oos_days": int(len(x)), "reps": reps, "crash_prob": CRASH_PROB,
            "crash_days": [{"d": str(r.d.date()), "pnl": float(r.pnl), "scaled_to_ref_lot": float(r.pnl_unit * ref_lot)}
                           for r in crash.itertuples()],
            "years_with_crash": int(hit.sum()), "without": summ(base), "with": summ(inj)}


# ---------------------------------------------------------------- 5. days to expiry


def dte_block(day: pd.DataFrame) -> dict:
    out = {}
    for w in ("full", "oos"):
        m = _windows(day["d"])[w]
        g = day[m]
        rows = {}
        for b in DTE_BUCKETS:
            h = g[g["dte_bucket"] == b]
            rows[b] = {"days": int(len(h)), "net": float(h["pnl"].sum()), "mean": float(h["pnl"].mean()) if len(h) else None,
                       "hit_rate": float((h["pnl"] > 0).mean()) if len(h) else None,
                       "net_points_per_unit": float(h["pnl_unit"].sum())}
        out[w] = rows
    return out


def _dte(days: pd.Series, expiry: pd.Series, sessions: np.ndarray) -> np.ndarray:
    """Trading sessions in (d, expiry] from the stored calendar; weekdays past its last session (no 2026 data read)."""
    sess = np.sort(sessions.astype("datetime64[D]"))
    dd = days.to_numpy().astype("datetime64[D]")
    ex = expiry.to_numpy().astype("datetime64[D]")
    last = sess[-1]
    inside = np.minimum(ex, last)
    n = np.searchsorted(sess, inside, side="right") - np.searchsorted(sess, dd, side="right")
    one = np.timedelta64(1, "D")
    beyond = np.where(ex > last, np.busday_count(last + one, ex + one), 0)
    return n + beyond


# ---------------------------------------------------------------- day table per template


def day_table(key: str, lab: pd.DataFrame, sessions: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = reconstruct(load_trades(key), key)
    tr["short_qty_expiring"] = np.where((tr["side"] == "SELL") & (tr["expiry"] == tr["d"]), tr["qty"], 0)
    tr["pnl_unit"] = tr["net_pnl"] / tr["qty"]
    agg = tr.groupby("d").agg(gross_t=("gross_pnl", "sum"), costs_t=("costs", "sum"), net_t=("net_pnl", "sum"),
                              slippage=("slippage", "sum"), slip_base=("slip_base", "sum"), slippage_tf=("slippage_tf", "sum"),
                              ambiguous_fills=("ambiguous_fills", "sum"), pnl_unit=("pnl_unit", "sum"),
                              lot=("lot_size", "first"), spot=("spot_at_entry", "first"), expiry=("expiry", "min"),
                              short_qty_expiring=("short_qty_expiring", "sum"))
    g = lab[(lab["template"] == key) & lab["ok"] & lab["traded"]].set_index("d")
    day = g.join(agg, how="left").reset_index()
    if day["net_t"].isna().any():
        raise RuntimeError(f"{key}: stored trades missing for {int(day['net_t'].isna().sum())} traded days")
    day["pct_notional"] = day["pnl"] / (day["spot"] * day["lot"]) * 100
    day["is_expiry"] = day["expiry"] == day["d"]
    post = day["d"] >= pd.Timestamp(EXPIRY_ADDON_FROM)
    day["addon_est"] = np.where(post, EXPIRY_ADDON_PCT / 100 * day["spot"] * day["short_qty_expiring"], 0.0)
    day["margin_ex_addon"] = day["margin"] - day["addon_est"]
    n = _dte(day["d"], day["expiry"], sessions)
    day["dte"] = n
    day["dte_bucket"] = np.where(n >= 4, "4+", n.astype(str))
    return day.sort_values("d").reset_index(drop=True), tr


# ---------------------------------------------------------------- 6-8. family-wise, deflated, per entry


def candidates(res: dict, lab: pd.DataFrame) -> pd.DataFrame:
    """OOS daily series: every model_results entry's filtered series (pnl x taken) plus each template's take-all."""
    preds = load_predictions(res)
    cols = {}
    for k, p in preds.items():
        cols[f"{k}:filtered"] = pd.Series((p["pnl"] * p["taken"].astype(float)).to_numpy(), index=p["date"])
    for k in labels.TEMPLATES:
        if k in preds:
            p = preds[k]
            ref = lab[(lab["template"] == k) & lab["ok"] & lab["traded"]].set_index("d")["pnl"].reindex(p["date"])
            if not np.allclose(ref.to_numpy(float), p["pnl"].to_numpy(float), atol=0.01, equal_nan=False):
                raise RuntimeError(f"{k}: stored predictions' pnl differ from the labels")
            cols[f"{k}:take_all"] = pd.Series(p["pnl"].to_numpy(), index=p["date"])
    df = pd.DataFrame(cols).sort_index().fillna(0.0)
    return df[(df.index >= pd.Timestamp(OOS_START)) & (df.index <= _END_TS)]


def entry_stats(x: np.ndarray) -> dict:
    sr = evalx.sharpe(x)
    g3, g4 = evalx.moments(x)
    dd = evalx.drawdown(x)
    se = evalx.sharpe_se_annual(x) if np.isfinite(sr) else float("nan")
    sra = sr * math.sqrt(252) if np.isfinite(sr) else float("nan")
    shrink = {str(pm): evalx.shrink_sharpe(sra, se, pm, PRIOR_SD) if np.isfinite(sra) else None
              for pm in (PRIOR_MEAN, *PRIOR_SENS)}
    return {"days": int(len(x)), "active_days": int((x != 0).sum()), "net": float(x.sum()), "sharpe_annual": sra,
            "psr": evalx.psr(x), "psr_newey_west": evalx.psr(x, newey_west=True), "nw_ratio": evalx.nw_ratio(x),
            "nw_lags": evalx.nw_lags(len(x)),
            "min_trl_days": evalx.min_trl(x, alpha=MINTRL_ALPHA), "min_trl_days_newey_west": evalx.min_trl(x, alpha=MINTRL_ALPHA, newey_west=True),
            "cvar95": evalx.cvar(x, 0.95), "cvar99": evalx.cvar(x, 0.99), "max_drawdown": dd["max_drawdown"],
            "max_drawdown_days": dd["max_duration"], "sortino": evalx.sortino(x), "skew": g3, "kurtosis": g4,
            "sharpe_se_annual_nw": se, "shrinkage": shrink}


def familywise(cand: pd.DataFrame, reps: int) -> dict:
    m = cand.to_numpy(float)
    s = evalx.spa(m, reps=reps, seed=SEED)
    out = {"candidates": list(cand.columns), "n_days": int(len(cand)), "benchmark": "zero", "spa": s, "stepm": {}}
    for a in ALPHAS:
        r = evalx.stepm(m, alpha=a, reps=reps, seed=SEED)
        out["stepm"][str(a)] = {"significant": [c for c, v in zip(cand.columns, r["rejected"]) if v], "critical": r["critical"]}
    out["spa_reject_at"] = {str(a): bool(s["p_consistent"] < a) for a in ALPHAS}
    return out


def deflated_block(cand: pd.DataFrame, reg: dict, stats: dict) -> dict:
    tr = reg["trials"]
    sh_all = np.array([t["sharpe_daily"] for t in tr if t["sharpe_daily"] is not None])
    sh_sp = np.array([t["sharpe_daily"] for t in tr if t["sharpe_daily"] is not None and t["family"] == "short_premium"])
    fams = sorted({t["family"] for t in tr if t["sharpe_daily"] is not None})
    v_all = float(np.var(sh_all, ddof=1))
    v_sp = float(np.var(sh_sp, ddof=1)) if len(sh_sp) > 1 else float("nan")
    rho = evalx.avg_corr(cand.to_numpy(float))
    M = cand.shape[1]
    n_variants = {"raw_registry_count": float(reg["count"]), "effective": evalx.effective_n(rho, M),
                  "families": float(len(fams))}
    ranked = sorted(cand.columns, key=lambda c: -(stats[c]["sharpe_annual"] if stats[c]["sharpe_annual"] is not None
                                                  and np.isfinite(stats[c]["sharpe_annual"]) else -1e9))[:TOP_K]
    sr0 = {f"{nk}|{vk}": evalx.expected_max_sharpe(nv, vv) for nk, nv in n_variants.items()
           for vk, vv in (("var_all", v_all), ("var_short_premium", v_sp))}
    rows = {}
    for c in ranked:
        x = cand[c].to_numpy(float)
        rows[c] = {"sharpe_daily": evalx.sharpe(x), "sharpe_annual": stats[c]["sharpe_annual"],
                   "dsr": {k: evalx.psr(x, v) for k, v in sr0.items()}}
    # what drives the spread: SR0 scales with sqrt(V) and with the N-dependent factor
    fac = {nk: evalx.expected_max_sharpe(nv, 1.0) for nk, nv in n_variants.items()}
    lo, hi = min(sr0.values()), max(sr0.values())
    nspread = max(fac.values()) / min(fac.values()) if min(fac.values()) > 0 else float("inf")
    vspread = math.sqrt(max(v_all, v_sp) / min(v_all, v_sp)) if np.isfinite(v_sp) and min(v_all, v_sp) > 0 else float("nan")
    driver = ("the trial count N" if nspread > vspread else "the cross-trial variance V")
    return {"trial_ids_read": [t["id"] for t in tr], "n_variants": n_variants, "avg_pairwise_corr": rho, "avg_corr_clipped": min(max(rho, 0), 1), "M_candidates": M,
            "trials_with_sharpe": int(len(sh_all)), "families_with_sharpe": fams, "var_all": v_all, "var_short_premium": v_sp,
            "n_short_premium": int(len(sh_sp)), "sr0_daily": sr0, "N_factor_sqrtV1": fac, "top": rows,
            "explain": (f"SR0 = sqrt(V) x f(N). Across the N variants f(N) changes by a factor {nspread:.2f}; switching V "
                        f"from all trials to short_premium only changes sqrt(V) by a factor {vspread:.2f}, so the spread in "
                        f"the deflated figures is driven mainly by {driver}. SR0 ranges {lo:.4f} to {hi:.4f} per day."),
            "n_eff_formula_source": "N_eff = rho + (1 - rho) M: UNVERIFIED attribution (practitioner literature citing "
                                    "Lopez de Prado); used as a heuristic interpolation only"}


# ---------------------------------------------------------------- build


def build(log=print, write: bool = True, fw_reps: int = FW_REPS, crash_reps: int = CRASH_REPS) -> dict:
    """Compute everything from the stored files and (if write) save data/ml/rescore.json. Never logs a trial."""
    if not ml.ML_DIR.exists() or not labels.path().exists():
        log("rescore: no stored labels; nothing to do")
        return {"skipped": "data/ml or labels file absent"}
    registry.check_slice(START, END, "re-score")
    reg = registry_readonly()
    lab = load_labels()
    sessions = np.sort(lab["d"].unique())
    out: dict = {"constants": {k: v for k, v in globals().items() if k.isupper() and not k.startswith("_")},
                 "slice": [str(START), str(END)], "oos": [str(OOS_START), str(END)], "templates": {}}
    days = {}
    for key in labels.TEMPLATES:
        if key not in set(lab["template"]):
            continue
        day, tr = day_table(key, lab, sessions)
        days[key] = day
        exact = abs(float(day["pnl"].sum()) - float((day["gross_t"] + 0).sum() - day["costs_t"].sum()))
        out["templates"][key] = {
            "label": labels.TEMPLATES[key]["label"], "family": labels.TEMPLATES[key]["family"],
            "reconcile_net_minus_stored": float(day["net_t"].sum() - day["pnl"].sum()),
            "reconcile_gross_minus_costs": exact,
            "costs": cost_block(day), "per_unit": per_unit_block(day), "margin": margin_block(day),
            "early": early_block(day), "dte": dte_block(day)}
        log(f"rescore: {key} done ({len(day)} days)")
    last = days[next(iter(days))].sort_values("d")
    ref_lot = int(last["lot"].iloc[-1])
    out["crash"] = {k: crash_bootstrap(days[k], ref_lot, crash_reps) for k in CRASH_TEMPLATES if k in days}

    res = json.loads((ml.ML_DIR / "model_results.json").read_text()) if (ml.ML_DIR / "model_results.json").exists() else None
    if res and reg:
        cand = candidates(res, lab)
        stats = {c: entry_stats(cand[c].to_numpy(float)) for c in cand.columns}
        for c in stats:
            key = c.split(":")[0]
            stats[c]["hindsight"] = bool(res["templates"].get(key, {}).get("hindsight", False)) and c.endswith(":filtered")
        out["entries"] = stats
        out["familywise"] = familywise(cand, fw_reps)
        out["deflated"] = deflated_block(cand, reg, stats)
        out["registry_count_read"] = reg["count"]
    out["gate"] = gate(out)
    out["findings"] = findings(out)
    out["notes"] = NOTES
    out = _clean(out)
    if write:
        tmp = ml.ML_DIR / ".rescore.json.tmp"
        tmp.write_text(json.dumps(out, indent=1))
        tmp.replace(path())
        log(f"rescore written to {path()}")
    return out


def gate(out: dict) -> dict:
    t = out["templates"].get(GATE_TEMPLATE)
    if not t:
        return {"intraday_strangle_survives": None, "reason": "template missing"}
    net2 = t["costs"]["oos"]["net_flat"][f"{GATE_COST_MULT}x"]
    share = t["margin"][GATE_MARGIN_PERIOD]["infeasible_share_stored"]
    share_oos = t["margin"]["oos"]["infeasible_share_stored"]
    fail_cost, fail_margin = net2 <= 0, share > GATE_MAX_INFEASIBLE
    return {"intraday_strangle_survives": not (fail_cost or fail_margin), "oos_net_at_2x": net2,
            "fails_cost": bool(fail_cost), "infeasible_share": share, "infeasible_share_period": GATE_MARGIN_PERIOD,
            "infeasible_share_oos_info": share_oos, "fails_margin": bool(fail_margin),
            "rule": f"False if OOS net at {GATE_COST_MULT}x charges+slippage <= 0 OR stored margin > {MARGIN_CAP:,.0f} on more "
                    f"than {GATE_MAX_INFEASIBLE:.0%} of {GATE_MARGIN_PERIOD} ok & traded days"}


def findings(out: dict) -> list[str]:
    f = []
    T = out["templates"]
    s = T.get(GATE_TEMPLATE)
    if s:
        c = s["costs"]["oos"]
        f.append(f"Short strangle, out of sample: gross before slippage Rs {c['gross_before_slippage']:,.0f}, charges "
                 f"Rs {c['charges']:,.0f}, slippage Rs {c['slippage']:,.0f}; net Rs {c['net_flat']['1x']:,.0f} at 1x, "
                 f"Rs {c['net_flat']['2x']:,.0f} at 2x, Rs {c['net_flat']['3x']:,.0f} at 3x costs.")
        be = c["breakeven_slippage_pct"]
        f.append(f"Its break-even slippage is {be:.2f}% per side out of sample (engine assumes {FLAT_SLIP_PCT}%)."
                 if be is not None and be > 0 else "It loses out of sample even at zero slippage.")
        mg = s["margin"]
        y = mg.get("2025") or {}
        f.append(f"The approximate margin model puts it above Rs {MARGIN_CAP:,.0f} on {mg['full']['infeasible_share_stored']:.0%} "
                 f"of traded days 2018-2025 and {mg['oos']['infeasible_share_stored']:.0%} out of sample, but on "
                 f"{y.get('infeasible_share_stored', float('nan')):.0%} of 2025 days ({y.get('infeasible_share_without_addon', float('nan')):.0%} "
                 f"without the expiry-day add-on).")
    pos = [k for k, t in T.items() if (t["costs"]["oos"]["net_flat"]["1x"] or 0) > 0]
    f.append(f"Templates with positive out-of-sample net at stored costs: {', '.join(pos) if pos else 'none'}; "
             f"still positive at 2x: {', '.join(k for k in pos if T[k]['costs']['oos']['net_flat']['2x'] > 0) or 'none'}.")
    fw = out.get("familywise")
    if fw:
        hs = {c for c, e in out.get("entries", {}).items() if e.get("hindsight")}
        tag = lambda cs: ", ".join(c + (" (hindsight rule)" if c in hs else "") for c in cs)
        sig5, sig10 = fw["stepm"]["0.05"]["significant"], fw["stepm"]["0.1"]["significant"]
        f.append(f"Across {len(fw['candidates'])} out-of-sample series at stored 1x costs, Hansen SPA consistent p = "
                 f"{fw['spa']['p_consistent']:.3f}; StepM finds {tag(sig5) or 'no'} series significantly positive at 5% and "
                 f"{tag(sig10) or 'none'} at 10% family-wise.")
    dfl = out.get("deflated")
    if dfl and dfl["top"]:
        c0, r0 = next(iter(dfl["top"].items()))
        vals = [v for v in r0["dsr"].values() if v is not None]
        if vals:
            f.append(f"The best out-of-sample series ({c0}, annualised Sharpe {r0['sharpe_annual']:.2f}) has a deflated Sharpe "
                     f"between {min(vals):.2f} and {max(vals):.2f} depending on the trial count and variance used.")
    cr = out.get("crash", {}).get(GATE_TEMPLATE)
    if cr:
        f.append(f"Bootstrapped one-year P&L at a lot of {cr['ref_lot']} for the strangle: median Rs {cr['without']['annual_pnl']['p50']:,.0f}, "
                 f"5th percentile Rs {cr['without']['annual_pnl']['p5']:,.0f}; with a {CRASH_PROB:.0%} yearly chance of its {CRASH_DAYS} worst "
                 f"2020 days arriving as one block the 1st percentile moves from Rs {cr['without']['annual_pnl']['p1']:,.0f} to Rs {cr['with']['annual_pnl']['p1']:,.0f}.")
    g = out.get("gate", {})
    f.append(f"Pre-declared gate: intraday_strangle_survives = {g.get('intraday_strangle_survives')} "
             f"(cost test {'failed' if g.get('fails_cost') else 'passed'}, margin test {'failed' if g.get('fails_margin') else 'passed'}).")
    return f[:10]
