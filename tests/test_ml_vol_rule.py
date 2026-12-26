"""The fixed volatility rule: no look-ahead, and scored like a fitted filter."""
import numpy as np
import pandas as pd

from fnolab.ml import vol_rule


def _series(n=1100, seed=5):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2018-01-01", periods=n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.9 * x[i - 1] + rng.normal(0, 0.2)
    rv = pd.Series(np.exp(2.3 + x), index=d)
    vix = pd.Series(np.exp(2.8 + 0.5 * x + rng.normal(0, 0.1, n)), index=d)
    return rv, vix


def test_decision_for_a_day_ignores_that_day_and_everything_after():
    rv, vix = _series()
    base = vol_rule.decisions(rv, vix)
    k = 900
    rv2, vix2 = rv.copy(), vix.copy()
    rv2.iloc[k:] *= 5.0                    # that session's own realised volatility and all later ones
    vix2.iloc[k + 1:] *= 3.0               # later sessions' implied (row k's own is known before entry)
    pd.testing.assert_frame_equal(base.iloc[:k + 1], vol_rule.decisions(rv2, vix2).iloc[:k + 1])
    rv3 = rv.copy(); rv3.iloc[k - 1] *= 5.0
    assert vol_rule.decisions(rv3, vix)["forecast"].iloc[k] != base["forecast"].iloc[k]   # and it does use d-1


def test_median_is_over_the_previous_window_only():
    rv, vix = _series()
    d = vol_rule.decisions(rv, vix)
    k = 950
    assert d["median"].iloc[k] == np.median(d["ratio"].iloc[k - vol_rule.WINDOW:k])
    first = d["take"].first_valid_index()
    assert d["ratio"].loc[:first].notna().sum() == vol_rule.WINDOW + 1                    # a full window before the first reading
    assert set(d["take"].dropna().unique()) <= {0.0, 1.0} and 0.3 < d["take"].mean() < 0.7


def test_scored_decisions_are_exactly_the_rule():
    rv, vix = _series()
    d = vol_rule.decisions(rv, vix)
    pnl = pd.Series(np.random.default_rng(1).normal(50, 1000, len(rv)), index=rv.index)
    ev = vol_rule.evaluate(d, pnl)
    p = pd.DataFrame(ev["predictions"]).set_index(pd.to_datetime([x["date"] for x in ev["predictions"]]))
    assert (p["taken"] == (d["take"].reindex(p.index).fillna(0) == 1)).all() and ev["days"] == len(p) > 250
    assert ev["verdict"] in ("no evidence", "weak", "supported") and ev["model"]["window"] == vol_rule.WINDOW


def test_mirror_rule_is_the_complement_and_equally_causal():
    rv, vix = _series()
    low, high = vol_rule.decisions(rv, vix, "below"), vol_rule.decisions(rv, vix, "above")
    known = low["take"].notna()
    assert (high["take"].notna() == known).all() and ((low["take"] + high["take"])[known] <= 1).all()
    assert ((low["take"] + high["take"])[known] == 1).mean() > 0.99          # complements except exact ties
    k = 900
    rv2 = rv.copy(); rv2.iloc[k:] *= 5.0
    pd.testing.assert_frame_equal(high.iloc[:k + 1], vol_rule.decisions(rv2, vix, "above").iloc[:k + 1])
    assert vol_rule.RULES[vol_rule.KEY_HIGH]["hindsight"] and vol_rule.RULES[vol_rule.KEY_HIGH]["spec"] != vol_rule.SPEC
