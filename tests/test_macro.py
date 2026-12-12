"""Global/macro data: alignment to what India knew at each close, FRED parsing, macro signals, sensitivity. No network."""
import numpy as np
import pandas as pd
import pytest

from fnolab.analysis import sensitivity, signals
from fnolab.data import macro

T = pd.Timestamp


def ser(pairs):
    return pd.Series([v for _, v in pairs], index=pd.DatetimeIndex([T(d) for d, _ in pairs]), dtype=float)


def seen(s, sessions, timing, frequency="daily", stale_days=10):
    out = macro.align_series(s, pd.DatetimeIndex([T(d) for d in sessions]), timing, frequency, stale_days)
    return [None if np.isnan(v) else v for v in out]


# ---------------------------------------------------------------- alignment (the crux)

# US closes around Independence Day 2024 (Thu 4 July: US closed, India open), then two days India skips.
US = ser([("2024-07-01", 99), ("2024-07-02", 100), ("2024-07-03", 101), ("2024-07-05", 102), ("2024-07-08", 103),
          ("2024-07-09", 104), ("2024-07-10", 105)])


def test_us_prev_day_uses_only_closes_dated_before_the_session():
    sessions = ["2024-06-28", "2024-07-02", "2024-07-03", "2024-07-04", "2024-07-05", "2024-07-08", "2024-07-11",
                "2024-07-19", "2024-07-22"]
    assert seen(US, sessions, "us_prev_day") == [
        None,    # before the series starts
        99,      # Tue 2 Jul: Monday's US close, not Tuesday's (that happens after India closes)
        100,
        101,     # Thu 4 Jul: Wednesday's close
        101,     # Fri 5 Jul: the US was shut on the 4th, so still Wednesday's close
        102,     # Monday: Friday's US close
        105,     # Thu 11 Jul after India skipped 9 and 10 Jul: the latest US close before, the 10th
        105,     # 9 days after the last value: still used
        None,    # 12 days after the last value: too stale
    ]


def test_same_day_classes_use_the_session_date_itself():
    sessions = ["2024-07-02", "2024-07-04", "2024-07-05", "2024-07-08"]
    for timing in ("asia_same_day", "india_same_day", "fx_reference"):
        assert seen(US, sessions, timing) == [100, 101, 102, 103], timing  # 4 Jul: no print that day -> the 3rd's


def test_late_release_waits_for_the_next_day_publication():
    s = ser([("2024-07-10", 1.0), ("2024-07-11", 2.0), ("2024-07-12", 3.0)])  # Wed, Thu, Fri
    # Wed's value is posted Thu evening IST -> first used Fri; Thu's -> Mon; Fri's -> posted Mon evening -> Tue.
    assert seen(s, ["2024-07-11", "2024-07-12", "2024-07-15", "2024-07-16"], "us_late_release") == [None, 1.0, 2.0, 3.0]


def test_weekly_release_waits_for_the_wednesday_after_the_week():
    s = ser([("2024-06-28", 1.0), ("2024-07-01", 2.0), ("2024-07-05", 3.0)])  # Fri of one week, Mon and Fri of the next
    # the week of 24-28 Jun is usable from Wed 3 Jul; the week of 1-5 Jul from Wed 10 Jul
    assert seen(s, ["2024-07-02", "2024-07-03", "2024-07-09", "2024-07-10", "2024-07-19", "2024-07-22"],
                "weekly_release", stale_days=16) == [None, 1.0, 1.0, 3.0, 3.0, None]  # 22 Jul: 5 Jul is 17 days old


def test_monthly_release_lag_and_staleness():
    s = ser([("2024-04-01", 6.0), ("2024-05-01", 6.5)])  # reference months April and May
    assert seen(s, ["2024-05-31", "2024-06-03", "2024-06-28", "2024-07-01", "2024-08-30", "2024-09-05"],
                "monthly_release", "monthly") == [None, 6.0, 6.0, 6.5, 6.5, None]
    # April's figure is first used on 1 June, May's on 1 July; 66 days after that with no newer figure -> NaN


def test_quarterly_release_lag():
    s = ser([("2024-01-01", 7.0), ("2024-04-01", 8.0)])  # Jan-Mar and Apr-Jun quarters
    assert seen(s, ["2024-06-28", "2024-07-01", "2024-09-30", "2024-10-01", "2025-03-10"],
                "quarterly_release", "quarterly") == [None, 7.0, 7.0, 8.0, None]


@pytest.mark.parametrize("timing,frequency", [("us_prev_day", "daily"), ("asia_same_day", "daily"), ("fx_reference", "daily"),
                                              ("india_same_day", "daily"), ("us_late_release", "daily"),
                                              ("weekly_release", "daily"), ("monthly_release", "monthly"),
                                              ("quarterly_release", "quarterly"), ("india_next_day", "daily"),
                                              ("monthly_release_late", "monthly")])
def test_dropping_later_observations_changes_nothing_already_seen(timing, frequency):
    """If a session could see a value, it must have been dated on or before that session."""
    days = pd.bdate_range("2023-01-02", "2024-12-31")
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(size=len(days)), index=days)
    if frequency != "daily":
        s = s.resample("MS" if frequency == "monthly" else "QS").first()
    sessions = pd.bdate_range("2023-01-02", "2025-06-30")
    full = macro.align_series(s, sessions, timing, frequency, 16)
    for cut in ("2023-06-15", "2024-02-29", "2024-11-01"):
        part = macro.align_series(s[s.index <= T(cut)], sessions, timing, frequency, 16)
        upto = sessions <= T(cut)
        np.testing.assert_array_equal(full[upto], part[upto])


def test_aligned_has_one_column_per_key_and_never_raises(monkeypatch):
    idx = pd.DatetimeIndex([T("2024-07-08"), T("2024-07-09")])

    def broken(key):
        raise OSError("no data")
    monkeypatch.setattr(macro, "raw", broken)
    out = macro.aligned(idx)
    assert list(out.columns) == [f"m_{k}" for k in macro.COLUMNS]
    assert out.isna().all().all()


def test_aligned_derived_change_follows_its_parent(monkeypatch):
    monkeypatch.setattr(macro, "raw", lambda key: {"sp500": US, "sp500_chg": US.pct_change().dropna() * 100}.get(key, pd.Series(dtype=float)))
    out = macro.aligned(pd.DatetimeIndex([T("2024-07-05"), T("2024-07-08")]))
    assert out["m_sp500"].tolist() == [101, 102]
    assert out["m_sp500_chg"].tolist() == pytest.approx([1.0, (102 / 101 - 1) * 100])


def test_columns_are_well_formed():
    classes = {"asia_same_day", "india_same_day", "fx_reference", "us_prev_day", "us_late_release", "weekly_release",
               "monthly_release", "quarterly_release", "india_next_day", "monthly_release_late"}
    for key, c in macro.COLUMNS.items():
        assert c["timing"] in classes and c["frequency"] in ("daily", "monthly", "quarterly"), key
        assert c["label"] and c["unit"] and c["source"] and c["note"], key
        assert bool(c["fred"]) + bool(c["bis"]) + bool(c["oecd"]) + bool(c["local"]) + bool(c["parent"]) == 1, key
        if c["parent"]:
            assert macro.COLUMNS[c["parent"]]["timing"] == c["timing"], key


# ---------------------------------------------------------------- FRED CSV

FRED_SAMPLE = """observation_date,SP500
2024-07-02,5509.01
2024-07-03,5537.02
2024-07-04,
2024-07-05,5567.19
2024-07-08,.
"""


def test_parse_fred_drops_missing_rows():
    s = macro.parse_fred(FRED_SAMPLE)
    assert list(s.index.strftime("%Y-%m-%d")) == ["2024-07-02", "2024-07-03", "2024-07-05"]
    assert s.iloc[-1] == pytest.approx(5567.19)


def test_parse_fred_refuses_a_web_page():
    with pytest.raises(ValueError):
        macro.parse_fred("<!DOCTYPE html><html>This site requires JavaScript</html>")


# ---------------------------------------------------------------- signals

def fr(**cols):
    n = len(next(iter(cols.values())))
    return pd.DataFrame({f"m_{k}": np.array(v, dtype=float) for k, v in cols.items()},
                        index=pd.bdate_range("2024-01-01", periods=n))


nan = np.nan


def run(key, f, **params):
    return [None if np.isnan(v) else bool(v) for v in pd.Series(signals.REGISTRY[key].fn(f, **params), index=f.index).astype(float)]


CASES = [
    ("rupee_weakened", dict(usdinr=[100, 100, 101.5, 100.5, nan]), dict(pct=1, days=2), [None, None, True, False, None]),
    ("rupee_strengthened", dict(usdinr=[100, 100, 101.5, 100, nan]), dict(pct=1, days=1), [None, False, False, True, None]),
    ("rupee_low", dict(usdinr=[1, 2, 3, 2, 4]), dict(days=3), [None, None, True, False, True]),
    ("rupee_high", dict(usdinr=[1, 2, 3, 2, 4]), dict(days=3), [None, None, False, True, False]),
    ("dollar_up", dict(dollar=[100, 101.5, 101.6, nan]), dict(pct=1, days=1), [None, True, False, None]),
    ("dollar_down", dict(dollar=[100, 98.5, 98.4, nan]), dict(pct=1, days=1), [None, True, False, None]),
    ("us10y_rose", dict(us10y=[4.0, 4.25, 4.30, 4.0, nan]), dict(bp=20, days=1), [None, True, False, False, None]),
    ("us10y_fell", dict(us10y=[4.0, 4.25, 4.30, 4.0, nan]), dict(bp=20, days=1), [None, False, False, True, None]),
    ("us_curve_inverted", dict(us2y=[4, 5, nan], us10y=[4.5, 4.5, 4]), {}, [False, True, None]),
    ("hy_spread_widened", dict(hy_spread=[3.0, 3.4, 3.5]), dict(bp=30, days=1), [None, True, False]),
    ("fed_hiked", dict(fed_target=[5, 5.25, 5.25, 5.0]), dict(days=1), [None, True, False, False]),
    ("fed_cut", dict(fed_target=[5, 5.25, 5.25, 5.0]), dict(days=1), [None, False, False, True]),
    ("sp500_fell", dict(sp500_chg=[-2, -1, 0.5, nan, 2]), dict(pct=1.5), [True, False, False, None, False]),
    ("sp500_rose", dict(sp500_chg=[-2, -1, 0.5, nan, 2]), dict(pct=1.5), [False, False, False, None, True]),
    ("nasdaq_fell", dict(nasdaq_chg=[-2.5, -1.9, nan]), dict(pct=2), [True, False, None]),
    ("nasdaq_rose", dict(nasdaq_chg=[2.5, 1.9, nan]), dict(pct=2), [True, False, None]),
    ("sp500_below_average", dict(sp500=[10, 11, 12, 9, nan]), dict(days=3), [None, None, False, True, None]),
    ("sp500_high", dict(sp500=[10, 11, 12, 9, 13]), dict(days=3), [None, None, True, False, True]),
    ("us_vix_above", dict(us_vix=[20, 30, nan]), dict(level=25), [False, True, None]),
    ("us_vix_jump", dict(us_vix_chg=[25, 10, nan]), dict(pct=20), [True, False, None]),
    ("crude_up", dict(brent=[80, 85, 86, nan]), dict(pct=5, days=1), [None, True, False, None]),
    ("crude_down", dict(brent=[80, 75, 74, nan]), dict(pct=5, days=1), [None, True, False, None]),
    ("crude_high", dict(brent=[80, 85, 84, 90]), dict(days=2), [None, True, False, True]),
    ("gold_up", dict(gold=[50, 52, 52.5, nan]), dict(pct=3, days=1), [None, True, False, None]),
    ("nikkei_fell", dict(nikkei_chg=[-1.6, -1.4, nan]), dict(pct=1.5), [True, False, None]),
    ("nikkei_rose", dict(nikkei_chg=[1.6, 1.4, nan]), dict(pct=1.5), [True, False, None]),
    ("india_vix_above", dict(india_vix=[19, 21, nan]), dict(level=20), [False, True, None]),
    ("india_vix_jump", dict(india_vix_chg=[16, 14, nan]), dict(pct=15), [True, False, None]),
    ("india_callrate_up", dict(in_callrate_chg=[0.2, 0.1, -0.2, nan]), dict(bp=15), [True, False, False, None]),
    ("india_callrate_down", dict(in_callrate_chg=[0.2, 0.1, -0.2, nan]), dict(bp=15), [False, False, True, None]),
    ("india_repo_hike", dict(in_repo=[6.0, 6.0, 6.25, 6.25, 6.0, nan]), dict(days=1), [None, False, True, False, False, None]),
    ("india_repo_cut", dict(in_repo=[6.0, 6.0, 6.25, 6.25, 6.0, nan]), dict(days=2), [None, None, False, False, True, None]),
    ("india_cpi_rose", dict(in_cpi_chg=[0.3, 0.2, 0.0, -0.4, nan]), dict(bp=25), [True, False, False, False, None]),
    ("india_cpi_fell", dict(in_cpi_chg=[0.3, 0.2, 0.0, -0.4, nan]), dict(bp=25), [False, False, False, True, None]),
    ("india_cpi_above", dict(in_cpi=[5.9, 6.0, 6.2, nan]), dict(level=6), [False, False, True, None]),
    ("india_iip_slow", dict(in_iip_yoy=[1.5, 2.0, 7.0, nan]), dict(level=2), [True, False, False, None]),
    ("india_iip_strong", dict(in_iip_yoy=[1.5, 6.0, 7.0, nan]), dict(level=6), [False, False, True, None]),
]


@pytest.mark.parametrize("key,cols,params,want", CASES, ids=[c[0] for c in CASES])
def test_macro_signal_exact_values(key, cols, params, want):
    assert run(key, fr(**cols), **params) == want


def test_every_macro_signal_is_covered_and_well_formed():
    macro_keys = {k for k, s in signals.REGISTRY.items() if s.needs == "macro"}
    assert macro_keys == {c[0] for c in CASES}
    for k in macro_keys:
        s = signals.REGISTRY[k]
        assert s.group == "Global and macro" and s.expect is None and s.describe.endswith(".")
        signals.clean_params(s, None)  # defaults inside their own bounds


def test_macro_signals_are_unknown_without_macro_columns():
    f = pd.DataFrame({"c": np.arange(300.0)}, index=pd.bdate_range("2024-01-01", periods=300))
    for k, s in signals.REGISTRY.items():
        if s.needs == "macro":
            assert pd.Series(s.fn(f, **signals.clean_params(s, None))).isna().all(), k


# ---------------------------------------------------------------- sensitivity

def _changes(idx, **cols):
    ch = pd.DataFrame(index=idx, columns=list(sensitivity._FACTORS), dtype=float)
    for k, v in cols.items():
        ch[k] = v
    return ch


def test_sensitivity_recovers_a_planted_beta():
    rng = np.random.default_rng(1)
    n = 800
    idx = pd.bdate_range("2021-01-01", periods=n)
    x = rng.normal(0, 0.8, n)                       # rupee daily % change
    nifty = rng.normal(0, 1.0, n)                   # independent of the rupee here
    y = 0.5 * x + 0.8 * nifty + rng.normal(0, 0.8, n)
    r = sensitivity.compute(pd.Series(y / 100, idx), pd.Series(nifty / 100, idx), _changes(idx, usdinr=x), days=750)["usdinr"]
    assert r["n"] == 750
    assert r["beta"] == pytest.approx(0.5, abs=0.1) and r["beta_ex_market"] == pytest.approx(0.5, abs=0.1)
    assert r["t_ex_market"] > 5 and "rise about 0.5" in r["reading"] and "beyond what the Nifty does" in r["reading"]


def test_a_stock_that_only_follows_the_market_has_no_beta_beyond_it():
    rng = np.random.default_rng(2)
    n = 800
    idx = pd.bdate_range("2021-01-01", periods=n)
    x = rng.normal(0, 1.0, n)                       # S&P 500's overnight % move
    nifty = 0.6 * x + rng.normal(0, 0.6, n)         # the Nifty reacts to it
    y = 1.0 * nifty + rng.normal(0, 0.5, n)         # the stock only follows the Nifty
    r = sensitivity.compute(pd.Series(y / 100, idx), pd.Series(nifty / 100, idx), _changes(idx, sp500=x))["sp500"]
    assert r["beta"] == pytest.approx(0.6, abs=0.1)
    assert abs(r["beta_ex_market"]) < 0.05 and abs(r["t_ex_market"]) < 3
    assert "no more than its link to the Nifty" in r["reading"]


def test_no_reading_on_short_samples_or_without_data():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2021-01-01", periods=100)
    x = rng.normal(size=100)
    out = sensitivity.compute(pd.Series(0.005 * x, idx), pd.Series(rng.normal(size=100) / 100, idx), _changes(idx, brent=x))
    assert out["brent"]["n"] == 100 and out["brent"]["reading"] == "No clear relationship in this period."
    assert out["gold"]["n"] == 0 and np.isnan(out["gold"]["beta"])


def test_factor_changes_units():
    m = pd.DataFrame({"m_us10y": [4.00, 4.10], "m_brent": [80.0, 84.0]})
    ch = sensitivity.factor_changes(m)
    assert ch["us10y"].iloc[1] == pytest.approx(1.0)   # 10 bp = one unit
    assert ch["brent"].iloc[1] == pytest.approx(5.0)   # percent
    assert ch["gold"].isna().all()
