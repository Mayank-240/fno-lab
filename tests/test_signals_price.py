"""Price signals (signals_price.py) on tiny hand-made frames: exact true / false / unknown values at each position."""
import numpy as np
import pandas as pd
import pytest

from fnolab.analysis import signals
from fnolab.analysis import signals_price as sp
from tests.test_signals import make_frame

N = np.nan


def fr(c, h=None, l=None, volume=None, bench=None):
    """A frame from explicit lists. High/low default to the close, volume to 1000, Nifty to a flat 1000."""
    c = np.asarray(c, dtype=float)
    n = len(c)
    f = pd.DataFrame({
        "c": c, "o": c,
        "h": c if h is None else np.asarray(h, dtype=float),
        "l": c if l is None else np.asarray(l, dtype=float),
        "volume": np.full(n, 1000.0) if volume is None else np.asarray(volume, dtype=float),
        "turnover": 1e8, "ret": np.concatenate([[N], c[1:] / c[:-1] - 1]),
        "bench_c": np.full(n, 1000.0) if bench is None else np.asarray(bench, dtype=float),
    }, index=pd.bdate_range("2024-01-01", periods=n, name="d"))
    f["bench_o"] = f["bench_c"]
    return f


def run(key, f, **params):
    return pd.Series(signals.REGISTRY[key].fn(f, **params), index=f.index).astype(float).to_numpy()


def check(key, f, expected, **params):
    np.testing.assert_array_equal(run(key, f, **params), np.asarray(expected, dtype=float), err_msg=key)


MINE = {
    # key: (group, expect, {param: (default, lo, hi, integer)})
    "new_high": ("Trend and momentum", "up", {"days": (252, 20, 500, True)}),
    "new_low": ("Trend and momentum", "down", {"days": (252, 20, 500, True)}),
    "range_breakout": ("Trend and momentum", "up", {"days": (60, 10, 250, True), "pct": (20, 5, 60, False)}),
    "golden_cross": ("Trend and momentum", "up", {"fast": (50, 5, 100, True), "slow": (200, 50, 400, True)}),
    "death_cross": ("Trend and momentum", "down", {"fast": (50, 5, 100, True), "slow": (200, 50, 400, True)}),
    "relative_strength_high": ("Trend and momentum", "up", {"days": (126, 20, 252, True), "pct": (10, 0, 100, False)}),
    "relative_strength_low": ("Trend and momentum", "down", {"days": (126, 20, 252, True), "pct": (10, 0, 100, False)}),
    "rs_line_new_high": ("Trend and momentum", "up", {"days": (252, 20, 500, True)}),
    "volume_surge_up": ("Volume and delivery", "up", {"times": (3, 1.5, 20, False), "days": (20, 5, 120, True)}),
    "volume_surge_down": ("Volume and delivery", "down", {"times": (3, 1.5, 20, False), "days": (20, 5, 120, True)}),
    "near_52w_high": ("Trend and momentum", "up", {"pct": (5, 0.5, 25, False)}),
    "deep_drawdown": ("Trend and momentum", None, {"pct": (30, 5, 90, False)}),
    "oversold_rsi": ("Trend and momentum", "up", {"level": (30, 5, 50, True), "length": (14, 5, 50, True)}),
    "overbought_rsi": ("Trend and momentum", "down", {"level": (70, 50, 95, True), "length": (14, 5, 50, True)}),
}


def test_registered_with_the_specified_settings():
    for key, (group, expect, params) in MINE.items():
        sig = signals.REGISTRY[key]
        assert (sig.group, sig.expect, sig.needs) == (group, expect, "price"), key
        assert {p.key: (p.default, p.lo, p.hi, p.integer) for p in sig.params} == params, key
        assert sig.describe and sig.label and sig.label[0].isupper(), key


# ---------------------------------------------------------------- highs and lows

def test_new_high_and_low():
    # rolling 3 max of c: -, -, 3, 3, 4, 4, 4. A tie with the window's best counts.
    check("new_high", fr([1, 2, 3, 2, 4, 4, 1]), [N, N, 1, 0, 1, 1, 0], days=3)
    check("new_low", fr([3, 2, 1, 2, 1, 5]), [N, N, 1, 0, 1, 0], days=3)


def test_default_one_year_window_warms_up_at_252():
    f = make_frame(300, seed=1)
    for key in ("new_high", "new_low", "rs_line_new_high", "near_52w_high", "deep_drawdown"):
        s = run(key, f, **signals.clean_params(signals.REGISTRY[key], None))
        assert np.isnan(s[:251]).all() and not np.isnan(s[251:]).any(), key


def test_near_high_and_deep_drawdown_boundaries():
    # highest close of the last 3 is 100 at positions 2..4
    check("near_52w_high", fr([100, 100, 100, 95, 94]), [N, N, 1, 1, 0], pct=5, days=3)   # exactly 5% below counts
    check("deep_drawdown", fr([100, 100, 100, 70, 71]), [N, N, 0, 1, 0], pct=30, days=3)  # exactly 30% below counts


# ---------------------------------------------------------------- breakout

def test_range_breakout_uses_previous_sessions_only():
    f = fr(c=[100, 100, 100, 105.5, 106], h=[102, 105, 103, 106, 106], l=[98, 97, 99, 99, 99])
    # day 3: previous highs 102,105,103 -> 105; range 105-97=8 is 8% of 100. Close 105.5 > 105 -> true.
    #        (if today's own high 106 were counted the answer would be false.)
    # day 4: previous highs 105,103,106 -> 106; close 106 is not ABOVE 106 -> false.
    check("range_breakout", f, [N, N, N, 1, 0], days=3, pct=20)


def test_range_breakout_width_boundary():
    f = fr(c=[100, 100, 111], h=[110, 105, 111], l=[90, 95, 100])
    # day 2: previous range 110-90 = 20, exactly 20% of the previous close 100: not narrower than 20%.
    check("range_breakout", f, [N, N, 0], days=2, pct=20)
    check("range_breakout", f, [N, N, 1], days=2, pct=20.5)


# ---------------------------------------------------------------- average crosses

def test_golden_and_death_cross():
    f = fr([1, 2, 3, 3, 1, 5])
    # 2-day avg: -, 1.5, 2.5, 3, 2, 3      3-day avg: -, -, 2, 2.67, 2.33, 3
    check("golden_cross", f, [N, N, 1, 1, 0, 0], fast=2, slow=3)
    check("death_cross", f, [N, N, 0, 0, 1, 0], fast=2, slow=3)
    for key in ("golden_cross", "death_cross"):
        assert np.isnan(run(key, f, fast=3, slow=3)).all()
        assert np.isnan(run(key, f, fast=4, slow=3)).all()


# ---------------------------------------------------------------- against the Nifty

def test_relative_strength_thresholds_and_missing_nifty():
    f = fr(c=[100, 100, 125, 100, 100, 100, 100], bench=[1000, 1000, 1125, 1125, N, 1125, 1125])
    # day 2: stock +25%, Nifty +12.5% -> +12.5 points.  day 3: stock 0%, Nifty +12.5% -> -12.5 points.
    # day 4 has no Nifty close, so day 4 and day 6 (which looks back to day 4) are unknown.
    check("relative_strength_high", f, [N, N, 1, 0, N, 0, N], days=2, pct=12)
    check("relative_strength_high", f, [N, N, 0, 0, N, 0, N], days=2, pct=12.5)
    check("relative_strength_low", f, [N, N, 0, 1, N, 0, N], days=2, pct=12)
    check("relative_strength_low", f, [N, N, 0, 0, N, 0, N], days=2, pct=12.5)


def test_stock_to_nifty_ratio_high():
    f = fr(c=[1, 2, 3, 2, 3, 4], bench=[1, 1, 1, 1, 1, N])
    check("rs_line_new_high", f, [N, N, 1, 0, 1, N], days=3)


# ---------------------------------------------------------------- volume

@pytest.mark.parametrize("vol, c_last, up, down", [
    (300, 11, 1, 0),   # exactly 3x the previous average, close up
    (300, 9, 0, 1),    # exactly 3x, close down
    (299, 11, 0, 0),   # just under 3x
    (300, 10, 0, 0),   # 3x but close unchanged
])
def test_volume_surge(vol, c_last, up, down):
    # average of the previous 3 sessions is 100. Were today counted it would be (100+100+vol)/3 and 3x never reached.
    f = fr(c=[10, 10, 10, c_last], volume=[100, 100, 100, vol])
    check("volume_surge_up", f, [N, N, N, up], times=3, days=3)
    check("volume_surge_down", f, [N, N, N, down], times=3, days=3)


# ---------------------------------------------------------------- RSI

def test_rsi_matches_hand_arithmetic():
    c = pd.Series([10, 11, 10, 12, 11, 13], dtype=float)
    # changes: +1 -1 +2 -1 +2. Length 3.
    ag, al = (1 + 0 + 2) / 3, (0 + 1 + 0) / 3          # seed: plain average of the first 3 changes
    r3 = 100 - 100 / (1 + ag / al)                       # 75
    ag, al = (ag * 2 + 0) / 3, (al * 2 + 1) / 3
    r4 = 100 - 100 / (1 + ag / al)                       # 54.55
    ag, al = (ag * 2 + 2) / 3, (al * 2 + 0) / 3
    r5 = 100 - 100 / (1 + ag / al)                       # 75
    got = sp.rsi(c, 3).to_numpy()
    assert np.isnan(got[:3]).all()
    assert got[3:] == pytest.approx([r3, r4, r5])
    assert got[3] == pytest.approx(75) and got[4] == pytest.approx(100 - 100 / 2.2)

    f = fr(c.to_list())
    check("oversold_rsi", f, [N, N, N, 0, 1, 0], level=60, length=3)
    check("overbought_rsi", f, [N, N, N, 1, 0, 1], level=70, length=3)


def test_rsi_level_boundaries():
    f = fr([10, 11, 10, 11, 10])  # changes +1 -1 +1 -1: average gain = average loss = 0.5, RSI exactly 50
    assert sp.rsi(f["c"], 4).iloc[4] == 50.0
    check("oversold_rsi", f, [N, N, N, N, 0], level=50, length=4)
    check("oversold_rsi", f, [N, N, N, N, 1], level=51, length=4)
    check("overbought_rsi", f, [N, N, N, N, 0], level=50, length=4)
    check("overbought_rsi", f, [N, N, N, N, 1], level=49, length=4)


def test_rsi_edge_cases():
    assert sp.rsi(pd.Series([1, 2, 3, 4, 5.0]), 3).to_numpy()[3:].tolist() == [100.0, 100.0]  # no falls at all
    assert np.isnan(sp.rsi(pd.Series([5.0] * 6), 3)).all()                                     # no movement at all
    # a missing close restarts the warm-up: 3 fresh changes are needed after it
    got = sp.rsi(pd.Series([1, 2, 3, 4, N, 5, 6, 7, 8.0]), 3).to_numpy()
    assert got[3] == 100 and np.isnan(got[4:8]).all() and got[8] == 100
