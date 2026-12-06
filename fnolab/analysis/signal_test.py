"""What a stock did after a signal fired, compared with what it does on any day.

Rules (each one exists to stop a signal looking better than it is):

* Entry is the OPEN of the session after the signal day; exit is the close `h` sessions after the signal day.
  The signal is known only at its day's close, so nothing is traded on information from the future.
* An "event" is the first session a signal turns true after being false (or unknown). A signal that stays true
  for forty days is one event, not forty.
* Per horizon, events closer together than the horizon are dropped (first one kept), so no two measured windows
  overlap. `events` is the count after that; statistics use only those.
* The yardstick is the stock's own return over the same horizon from EVERY session ("any day"), measured the
  same way. A rising stock makes every signal look good; the edge is the difference from that.
* The interval on the edge is a bootstrap over events (and over months for the pooled test, because events in
  different stocks on the same days are not independent).
* Fewer than MIN_EVENTS independent events: no verdict at all.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from fnolab.analysis import signals

HORIZONS = (5, 20, 60)
MIN_EVENTS = 20
REPS = 2000
PATH_DAYS = 60


def forward_returns(f: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Per session t: return from the open of t+1 to the close of t+h, for the stock (`r{h}`) and Nifty (`b{h}`)."""
    out = pd.DataFrame(index=f.index)
    entry, bentry = f["o"].shift(-1), f["bench_o"].shift(-1)
    for h in horizons:
        out[f"r{h}"] = f["c"].shift(-h) / entry - 1
        out[f"b{h}"] = f["bench_c"].shift(-h) / bentry - 1
    return out


def onsets(sig: pd.Series) -> np.ndarray:
    """Positions where the signal is true and was not true the session before."""
    on = sig.fillna(0).to_numpy() > 0.5
    prev = np.concatenate([[False], on[:-1]])
    return np.flatnonzero(on & ~prev)


def spaced(pos: np.ndarray, gap: int) -> np.ndarray:
    """Keep the first event, then only events at least `gap` sessions after the last one kept."""
    keep, last = [], -10**9
    for p in pos:
        if p - last >= gap:
            keep.append(p)
            last = p
    return np.array(keep, dtype=int)


def _interval(sample: np.ndarray, base: float, rng: np.random.Generator, groups: np.ndarray | None = None) -> tuple[float, float]:
    """90% bootstrap interval for mean(sample) - base. With `groups`, whole groups are resampled together."""
    if groups is None:
        idx = rng.integers(0, len(sample), size=(REPS, len(sample)))
        means = sample[idx].mean(axis=1)
    else:
        ids, inv = np.unique(groups, return_inverse=True)
        sums = np.bincount(inv, weights=sample, minlength=len(ids))
        counts = np.bincount(inv, minlength=len(ids))
        pick = rng.integers(0, len(ids), size=(REPS, len(ids)))
        means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    lo, hi = np.percentile(means - base, [5, 95])
    return float(lo), float(hi)


def _verdict(n: int, lo: float, hi: float, expect: str | None) -> dict:
    if n < MIN_EVENTS:
        return {"level": "none", "text": f"Too few independent events ({n}) to say anything. At least {MIN_EVENTS} are needed."}
    if lo > 0:
        d = "up"
    elif hi < 0:
        d = "down"
    else:
        return {"level": "flat", "text": "No measurable difference from an ordinary day: the likely range of the edge includes zero."}
    word = "better" if d == "up" else "worse"
    if expect is None:
        return {"level": "good" if d == "up" else "bad", "text": f"Returns after this signal were {word} than on an ordinary day."}
    if d == expect:
        return {"level": "good", "text": f"Returns after this signal were {word} than on an ordinary day, the direction it is usually read as."}
    return {"level": "bad", "text": f"Returns after this signal were {word} than on an ordinary day: the opposite of how it is usually read."}


def _horizon_stats(r: np.ndarray, b: np.ndarray, base_all: np.ndarray, h: int, expect, rng) -> dict:
    """r, b: stock and Nifty forward returns at the independent events; base_all: the stock's on every session."""
    ok = np.isfinite(r)
    r, b = r[ok], b[ok]
    base_all = base_all[np.isfinite(base_all)]
    n = int(len(r))
    base = float(base_all.mean()) if len(base_all) else np.nan
    out = {"horizon": h, "events": n, "any_day_mean": base * 100,
           "any_day_hit": float((base_all > 0).mean() * 100) if len(base_all) else None}
    if n == 0:
        return {**out, "mean": None, "median": None, "hit": None, "edge": None, "edge_lo": None, "edge_hi": None,
                "vs_nifty": None, "worst": None, "best": None, "verdict": _verdict(0, 0, 0, expect)}
    lo, hi = _interval(r, base, rng) if n >= 5 else (np.nan, np.nan)
    bn = b[np.isfinite(b)]
    return {**out, "mean": float(r.mean() * 100), "median": float(np.median(r) * 100), "hit": float((r > 0).mean() * 100),
            "edge": float((r.mean() - base) * 100), "edge_lo": lo * 100, "edge_hi": hi * 100,
            "vs_nifty": float((r[np.isfinite(b)] - bn).mean() * 100) if len(bn) else None,
            "worst": float(r.min() * 100), "best": float(r.max() * 100),
            "verdict": _verdict(n, lo, hi, expect)}


def _paths(f: pd.DataFrame, pos: np.ndarray, days: int = PATH_DAYS) -> np.ndarray:
    """Cumulative % return from the entry open, for sessions 1..days after each event; NaN past the end of data."""
    o, c = f["o"].to_numpy(), f["c"].to_numpy()
    out = np.full((len(pos), days), np.nan)
    for i, p in enumerate(pos):
        if p + 1 >= len(c) or not np.isfinite(o[p + 1]) or o[p + 1] <= 0:
            continue
        seg = c[p + 1: p + 1 + days]
        out[i, :len(seg)] = (seg / o[p + 1] - 1) * 100
    return out


def run(symbol: str, key: str, params: dict | None = None, horizons=HORIZONS, seed: int = 11) -> dict | None:
    """Test one signal on one stock. None when the stock has no price history."""
    sig = signals.REGISTRY[key]
    params = signals.clean_params(sig, params)
    f = signals.frame(symbol)
    if f.empty:
        return None
    if not signals.available(sig, f):
        return {"symbol": symbol, "signal": key, "params": params, "available": False}
    s = signals.evaluate(key, symbol, params)
    known = s.dropna()
    fwd = forward_returns(f, horizons)
    pos = onsets(s)
    rng = np.random.default_rng(seed)
    # the any-day yardstick is taken only over the span where the signal could be computed
    span = np.zeros(len(f), dtype=bool)
    if len(known):
        span[f.index.get_loc(known.index[0]):] = True
    rows = []
    for h in horizons:
        ev = spaced(pos, h)
        rows.append(_horizon_stats(fwd[f"r{h}"].to_numpy()[ev], fwd[f"b{h}"].to_numpy()[ev],
                                   fwd[f"r{h}"].to_numpy()[span], h, sig.expect, rng))
    # the path uses events spaced by the shortest horizon: more of them, so a steadier average. Later points
    # therefore rest on overlapping windows and need not equal the longer-horizon rows of the table.
    ev = spaced(pos, min(horizons))
    paths = _paths(f, ev)
    every = _paths(f, np.flatnonzero(span))
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns are expected near the end of the data
        after = np.nanmean(paths, axis=0) if len(ev) else np.full(PATH_DAYS, np.nan)
        any_day = np.nanmean(every, axis=0) if len(every) else np.full(PATH_DAYS, np.nan)
    after = np.where(np.isfinite(paths).sum(axis=0) >= 5, after, np.nan)  # an average of under five paths is noise
    path = pd.DataFrame({"day": np.arange(1, PATH_DAYS + 1), "after_signal": after, "any_day": any_day})
    events = pd.DataFrame({"d": f.index[pos], "close": f["c"].to_numpy()[pos],
                           **{f"r{h}": fwd[f"r{h}"].to_numpy()[pos] * 100 for h in horizons}})
    return {
        "symbol": symbol, "signal": key, "label": sig.label, "describe": sig.describe, "expect": sig.expect, "params": params,
        "available": True, "first_day": known.index[0] if len(known) else None, "last_day": f.index[-1],
        "sessions": int(len(known)), "true_sessions": int((known > 0.5).sum()), "fires": int(len(pos)),
        "on_now": bool(len(known) and known.index[-1] == f.index[-1] and known.iloc[-1] > 0.5),
        "last_fired": f.index[pos[-1]] if len(pos) else None,
        "horizons": rows, "path": path, "path_events": int(len(ev)), "events": events.iloc[::-1].head(200), "min_events": MIN_EVENTS,
    }


def pooled(symbols: list[str], key: str, params: dict | None = None, horizons=HORIZONS, seed: int = 11, progress=None) -> dict:
    """The same test across many stocks at once.

    Each stock's forward return has that stock's own any-day average for the horizon subtracted first, so the pooled
    figure is the edge itself. Events are grouped by calendar month for the interval: fifty stocks firing in the same
    week are closer to one observation than to fifty.
    """
    sig = signals.REGISTRY[key]
    params = signals.clean_params(sig, params)
    acc = {h: {"x": [], "r": [], "b": [], "m": [], "base": []} for h in horizons}
    used, skipped, per_stock = 0, 0, []
    for i, sym in enumerate(symbols):
        if progress:
            progress(i / max(len(symbols), 1))
        f = signals.frame(sym)
        if f.empty or not signals.available(sig, f):
            skipped += 1
            continue
        s = signals.evaluate(key, sym, params)
        known = s.dropna()
        if known.empty:
            skipped += 1
            continue
        used += 1
        fwd = forward_returns(f, horizons)
        pos = onsets(s)
        start = f.index.get_loc(known.index[0])
        month = (f.index.year * 12 + f.index.month).to_numpy()
        row = {"symbol": sym, "fires": int(len(pos))}
        for h in horizons:
            r_all = fwd[f"r{h}"].to_numpy()
            base = np.nanmean(r_all[start:]) if np.isfinite(r_all[start:]).any() else np.nan
            ev = spaced(pos, h)
            r, b = r_all[ev], fwd[f"b{h}"].to_numpy()[ev]
            ok = np.isfinite(r) & np.isfinite(base)
            a = acc[h]
            a["x"].append(r[ok] - base); a["r"].append(r[ok]); a["b"].append(b[ok]); a["m"].append(month[ev][ok])
            a["base"].append(r_all[start:][np.isfinite(r_all[start:])])
            row[f"n{h}"] = int(ok.sum())
            row[f"edge{h}"] = float((r[ok] - base).mean() * 100) if ok.any() else None
        per_stock.append(row)
    rng = np.random.default_rng(seed)
    rows = []
    for h in horizons:
        a = acc[h]
        cat = lambda k: np.concatenate(a[k]) if a[k] else np.array([])  # noqa: E731
        x, r, b, m, base_all = cat("x"), cat("r"), cat("b"), cat("m"), cat("base")
        n = int(len(x))
        st = {"horizon": h, "events": n, "months": int(len(np.unique(m))),
              "any_day_mean": float(base_all.mean() * 100) if len(base_all) else None,
              "any_day_hit": float((base_all > 0).mean() * 100) if len(base_all) else None}
        if n == 0:
            rows.append({**st, "mean": None, "median": None, "hit": None, "edge": None, "edge_lo": None, "edge_hi": None,
                         "vs_nifty": None, "verdict": _verdict(0, 0, 0, sig.expect)})
            continue
        lo, hi = _interval(x, 0.0, rng, m) if len(np.unique(m)) >= 5 else (np.nan, np.nan)
        independent = min(n, len(np.unique(m)) * 3)  # months are the real unit; do not let 500 same-week events pass as 500
        bn = np.isfinite(b)
        rows.append({**st, "mean": float(r.mean() * 100), "median": float(np.median(r) * 100), "hit": float((r > 0).mean() * 100),
                     "edge": float(x.mean() * 100), "edge_lo": lo * 100, "edge_hi": hi * 100,
                     "vs_nifty": float((r[bn] - b[bn]).mean() * 100) if bn.any() else None,
                     "verdict": _verdict(independent, lo, hi, sig.expect)})
    if progress:
        progress(1.0)
    ps = pd.DataFrame(per_stock)
    return {"signal": key, "label": sig.label, "describe": sig.describe, "expect": sig.expect, "params": params,
            "stocks_used": used, "stocks_skipped": skipped, "horizons": rows, "per_stock": ps, "min_events": MIN_EVENTS}
