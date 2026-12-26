"""Point-in-time features: unit checks on small synthetic frames, and leakage checks on the real data.

Leakage design: `features.compute` is pure (inputs in, table out). For sample sessions d we compare the row built
from the full inputs with the row built from inputs truncated to what existed before 09:20 on d
(`features.truncate`), and we perturb everything at/after 09:20 on d (and on later days, and daily/macro rows dated
d or later) and require d's row not to move. Negative controls perturb data that IS allowed (the 09:19 bar, the
previous session) and require the row to change, so the tests would notice an input that is silently ignored.
"""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from fnolab import config, ml
from fnolab.data import macro
from fnolab.ml import features as F
from fnolab.reference import rules

needs_data = pytest.mark.skipif(
    not (config.MINUTE_DIR / "NIFTY_SPOT.parquet").exists() or not any((config.EOD_DIR / "fo").glob("*.parquet")),
    reason="minute cache or daily F&O files not built")


# ---------------------------------------------------------------- synthetic helpers


def _session(day: str, n: int = 375, start: str = "09:15", step: float = 0.001, base: float = 100.0) -> pd.DataFrame:
    """n one-minute bars whose closes alternate +step/-step in log terms."""
    ts = pd.date_range(f"{day} {start}", periods=n, freq="min")
    lc = np.log(base) + step * (np.arange(n) % 2)
    c = np.exp(lc)
    return pd.DataFrame({"ts": ts, "o": c, "h": c * 1.0005, "l": c * 0.9995, "c": c})


def _empty_inputs(spot: pd.DataFrame, calendar) -> dict:
    return {"spot": spot,
            "opts": pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns]"), "expiry": pd.Series(dtype="datetime64[ns]"),
                                  "strike": pd.Series(dtype=int), "cp": pd.Series(dtype=str), "c": pd.Series(dtype=float)}),
            "expiries": pd.DataFrame({"d": pd.Series(dtype="datetime64[ns]"), "expiry": pd.Series(dtype="datetime64[ns]")}),
            "calendar": pd.DatetimeIndex(calendar),
            "fo": pd.DataFrame({"d": pd.Series(dtype="datetime64[ns]"), "fut_oi": pd.Series(dtype=float),
                                "pcr": pd.Series(dtype=float), "atm_iv": pd.Series(dtype=float)}),
            "macro": {k: pd.Series(dtype=float) for k in ("india_vix", "sp500", "us_vix", "brent", "usdinr", "us10y")}}


# ---------------------------------------------------------------- pure unit tests


def test_metadata_is_consistent():
    assert len(F.FEATURES) == len(set(F.KEYS)) and 20 <= len(F.FEATURES) <= 30
    for f in F.FEATURES:
        assert f["key"].startswith("f_") and f["known"] in ("prev_close", "entry") and f["label"] and f["describe"]


def test_realised_variance_full_and_short_session():
    full = F.daily_rv(_session("2024-01-02"))
    # 374 returns of +-0.001: mean square 1e-6, scaled to 375 bars and 252 days
    assert full["var"].iloc[0] == pytest.approx(1e-6 * 375 * 252)
    assert full["n"].iloc[0] == 375
    short = F.daily_rv(_session("2024-01-03", n=105))      # a Saturday special: same per-minute vol, same RV
    assert short["var"].iloc[0] == pytest.approx(full["var"].iloc[0])
    tiny = F.daily_rv(_session("2024-01-04", n=10))         # too few returns
    assert np.isnan(tiny["var"].iloc[0])


def test_overnight_return_is_not_in_realised_variance():
    a = _session("2024-01-02")
    b = _session("2024-01-03", base=130.0)                 # a 30% overnight gap
    rv = F.daily_rv(pd.concat([a, b], ignore_index=True))
    assert rv["var"].iloc[1] == pytest.approx(1e-6 * 375 * 252)


def test_har_averages_variance_then_takes_root():
    idx = pd.date_range("2024-01-01", periods=30, freq="B")
    var = pd.Series(np.r_[np.full(25, 0.01), np.full(5, 0.04)], index=idx)
    h = F.har(var)
    assert h["rv_1d"].iloc[-1] == pytest.approx(20.0)
    assert h["rv_5d"].iloc[-1] == pytest.approx(20.0)
    assert h["rv_5d"].iloc[-3] == pytest.approx(np.sqrt((2 * 0.01 + 3 * 0.04) / 5) * 100)
    assert h["rv_22d"].iloc[-1] == pytest.approx(np.sqrt((17 * 0.01 + 5 * 0.04) / 22) * 100)
    assert h["rv_22d"].iloc[:17].isna().all() and h["rv_22d"].iloc[17:].notna().all()   # needs 18 of 22
    gappy = var.copy()
    gappy.iloc[-2:] = np.nan
    assert np.isnan(F.har(gappy)["rv_5d"].iloc[-1])        # only 3 of 5 sessions


def test_prev_session_is_strictly_before():
    cal = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-04"])
    got = F.prev_session(pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]), cal)
    assert pd.isna(got[0])
    assert list(got[1:]) == list(pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-04"]))


def test_clip_drops_preopen_postclose_and_evening_sessions():
    pre = _session("2025-02-03", n=8, start="09:07", base=90.0)
    reg = _session("2025-02-03")
    post = _session("2025-02-03", n=31, start="15:30", base=200.0)
    muhurat = _session("2023-11-12", n=60, start="18:15")
    s = F.clip_regular(pd.concat([pre, reg, post, muhurat], ignore_index=True))
    assert s["ts"].min() == pd.Timestamp("2025-02-03 09:15") and s["ts"].max() == pd.Timestamp("2025-02-03 15:29")
    assert set(s["d"]) == {pd.Timestamp("2025-02-03")}


def test_compute_aligns_to_previous_session_and_leaves_gaps_nan():
    # sessions on the 1st, 2nd, (3rd: real session, no minute data), 4th; a Muhurat evening on the 5th; 8th
    days = {"2024-01-01": 100.0, "2024-01-02": 102.0, "2024-01-04": 105.0, "2024-01-08": 110.0}
    spot = pd.concat([_session(d, base=b) for d, b in days.items()] + [_session("2024-01-05", n=60, start="18:15", base=999.0)],
                     ignore_index=True)
    cal = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
    t = F.compute(_empty_inputs(spot, cal)).set_index("d")
    assert list(t.index) == list(pd.DatetimeIndex(list(days)))          # Muhurat session is not a row
    assert t["asof"].iloc[0] == pd.Timestamp("2024-01-01 09:20")
    last_close = {d: float(_session(d, base=b)["c"].iloc[-1]) for d, b in days.items()}
    # 2nd uses the 1st's session (no session before the 1st, so no 1-day return yet)
    assert t.loc["2024-01-02", "f_rv_1d"] == pytest.approx(np.sqrt(1e-6 * 375 * 252) * 100)
    assert np.isnan(t.loc["2024-01-02", "f_ret_1d"]) and np.isnan(t.loc["2024-01-01", "f_rv_1d"])
    assert t.loc["2024-01-02", "f_gap"] == pytest.approx((float(_session("2024-01-02", base=102.0)["o"].iloc[0]) / last_close["2024-01-01"] - 1) * 100)
    # the 4th's previous session is the 3rd, which has no minute data: NaN, not the 2nd's values
    assert np.isnan(t.loc["2024-01-04", "f_rv_1d"]) and np.isnan(t.loc["2024-01-04", "f_gap"])
    # the 8th skips the Muhurat evening and uses the 4th
    assert t.loc["2024-01-08", "f_gap"] == pytest.approx((float(_session("2024-01-08", base=110.0)["o"].iloc[0]) / last_close["2024-01-04"] - 1) * 100)
    assert t.loc["2024-01-08", "f_rv_1d"] == pytest.approx(np.sqrt(1e-6 * 375 * 252) * 100)
    # entry window: 09:15-09:19 only
    assert t.loc["2024-01-08", "f_or5_ret"] == pytest.approx((float(_session("2024-01-08", base=110.0)["c"].iloc[4]) / float(_session("2024-01-08", base=110.0)["o"].iloc[0]) - 1) * 100)
    assert t["f_weekday"].tolist() == [0.0, 1.0, 3.0, 0.0]


def test_compute_ignores_bars_from_0920_on_synthetic():
    spot = pd.concat([_session("2024-01-01"), _session("2024-01-02", base=101.0)], ignore_index=True)
    base = F.compute(_empty_inputs(spot, ["2024-01-01", "2024-01-02"])).set_index("d").loc["2024-01-02"]
    bumped = spot.copy()
    late = bumped["ts"] >= pd.Timestamp("2024-01-02 09:20")
    bumped.loc[late, ["o", "h", "l", "c"]] *= 1.5
    got = F.compute(_empty_inputs(bumped, ["2024-01-01", "2024-01-02"])).set_index("d").loc["2024-01-02"]
    pd.testing.assert_series_equal(base, got)


# ---------------------------------------------------------------- leakage on the real data

SAMPLE_DAYS = [date(2019, 6, 27),   # monthly expiry, weekly era just begun
               date(2023, 11, 13),  # Monday after the Sunday Muhurat session
               date(2024, 3, 4),    # Monday after the Saturday special session
               date(2024, 3, 28),   # expiry day
               date(2025, 2, 10),   # Feb 2025: pre-open and post-close bars in the cache
               date(2025, 5, 9),    # previous session 2025-05-08 has no minute data
               date(2025, 12, 31),  # last development day
               date(2026, 1, 6)]    # 2026 (features are not outcomes)


@pytest.fixture(scope="module")
def real():
    inputs = F.load_inputs(date(2019, 5, 1), date(2026, 1, 31))
    full = F.compute(inputs).set_index("d")
    return inputs, full


ENTRY = pd.Timedelta(hours=9, minutes=20)   # hard-coded here on purpose: the module's own cutoff is what is tested


def _truncate(inputs: dict, d) -> dict:
    """Independent of features.truncate: minute bars stamped before d 09:20, daily/macro rows dated before d."""
    D = pd.Timestamp(d)
    return {"spot": inputs["spot"][inputs["spot"]["ts"] < D + ENTRY],
            "opts": inputs["opts"][inputs["opts"]["ts"] < D + ENTRY],
            "expiries": inputs["expiries"][pd.to_datetime(inputs["expiries"]["d"]) < D],
            "calendar": inputs["calendar"][inputs["calendar"] < D],
            "fo": inputs["fo"][pd.to_datetime(inputs["fo"]["d"]) < D],
            "macro": {k: s[s.index < D] for k, s in inputs["macro"].items()}}


def test_entry_cutoff_is_0920():
    assert ml.ENTRY_TIME == "09:20" and F.ENTRY_MIN == 9 * 60 + 20 and F.OPEN_MIN == 9 * 60 + 15


def _row(inputs, d) -> pd.Series:
    return F.compute(inputs, d, d).set_index("d").loc[pd.Timestamp(d)]


def _same(a: pd.Series, b: pd.Series):
    assert a.index.equals(b.index)
    for k in F.KEYS:
        x, y = float(a[k]), float(b[k])
        assert (np.isnan(x) and np.isnan(y)) or x == pytest.approx(y, rel=1e-12, abs=1e-12), k


def _shift_entry(inputs, d, minutes: int, fn):
    """Apply fn to rows of minute frames at d 09:15 + `minutes` (and, for minutes=None, everything from d 09:20 on)."""
    out = dict(inputs)
    for key in ("spot", "opts"):
        f = inputs[key].copy()
        m = f["ts"] == pd.Timestamp(d) + pd.Timedelta(hours=9, minutes=15 + minutes)
        f.loc[m, "c"] = fn(f.loc[m, "c"])
        out[key] = f
    return out


@needs_data
@pytest.mark.parametrize("d", SAMPLE_DAYS)
def test_row_equals_rebuild_from_inputs_truncated_before_0920(real, d):
    inputs, full = real
    assert pd.Timestamp(d) in full.index
    _same(full.loc[pd.Timestamp(d)], _row(_truncate(inputs, d), d))
    _same(full.loc[pd.Timestamp(d)], _row(F.truncate(inputs, d), d))


@needs_data
def test_loaded_option_bars_are_all_before_0920(real):
    o = real[0]["opts"]
    m = o["ts"].dt.hour * 60 + o["ts"].dt.minute
    assert len(o) and m.min() >= 9 * 60 + 15 and m.max() <= 9 * 60 + 19


@needs_data
def test_daily_context_is_the_previous_sessions_row(real):
    """Pins the 'previous session' rule directly; the truncation test cannot see a US close dated d-1, which
    exists before 09:20 on d, so it is checked against macro.aligned at the previous session here."""
    inputs, full = real
    cal = inputs["calendar"]
    days = pd.DatetimeIndex([pd.Timestamp(d) for d in SAMPLE_DAYS])
    prev = F.prev_session(days, cal)
    m = macro.aligned(prev)
    for d, p in zip(days, prev):
        r = full.loc[d]
        assert p < d
        assert r["f_vix"] == pytest.approx(m.loc[p, "m_india_vix"]) and r["f_vix"] == pytest.approx(rules.vix_prev_close(d.date()))
        assert r["f_vix_chg"] == pytest.approx(m.loc[p, "m_india_vix_chg"])
        assert r["f_us_vix"] == pytest.approx(m.loc[p, "m_us_vix"])
        assert r["f_spx_chg"] == pytest.approx(m.loc[p, "m_sp500_chg"])
    v = np.array([rules.vix_prev_close(d.date()) for d in full.index])
    assert np.allclose(v, full["f_vix"].to_numpy(), equal_nan=True)


@needs_data
@pytest.mark.parametrize("d", SAMPLE_DAYS)
def test_perturbing_0920_and_later_does_not_move_the_row(real, d):
    inputs, full = real
    rng = np.random.default_rng(7)
    D = pd.Timestamp(d)
    cut = D + ENTRY
    p = dict(inputs)
    sp = inputs["spot"].copy()
    late = sp["ts"] >= cut
    for col in ("o", "h", "l", "c"):
        sp.loc[late, col] *= rng.uniform(0.8, 1.2, late.sum())
    p["spot"] = sp
    # option bars from 09:20 on: copy the 09:15-09:19 bars of d and of later days to later minutes, at silly prices
    o = inputs["opts"]
    extra = o[o["ts"] >= D + pd.Timedelta(hours=9, minutes=15)].copy()
    extra["ts"] = extra["ts"] + pd.Timedelta(minutes=5)          # 09:20-09:24
    extra["c"] = extra["c"] * 5 + 1
    bumped = o.copy()
    later_days = bumped["ts"] >= D + pd.Timedelta(days=1)
    bumped.loc[later_days, "c"] *= 3
    p["opts"] = pd.concat([bumped, extra], ignore_index=True)
    fo = inputs["fo"].copy()
    fo.loc[pd.to_datetime(fo["d"]) >= D, ["fut_oi", "pcr", "atm_iv"]] *= 1.7
    p["fo"] = fo
    ex = inputs["expiries"].copy()
    ex = pd.concat([ex, pd.DataFrame({"d": [D], "expiry": [D]})], ignore_index=True)   # a fake same-day listing
    p["expiries"] = ex
    p["macro"] = {k: s.where(s.index < D, s * 1.3 + 1) for k, s in inputs["macro"].items()}
    _same(full.loc[D], _row(p, d))


@needs_data
def test_negative_controls_allowed_data_does_move_the_row(real):
    inputs, full = real
    d = date(2024, 3, 4)
    D = pd.Timestamp(d)
    base = full.loc[D]
    # the 09:19 bar is known at entry: changing it moves the five-minute return and the straddle
    got = _row(_shift_entry(inputs, d, 4, lambda c: c * 1.01), d)
    assert got["f_or5_ret"] != pytest.approx(base["f_or5_ret"])
    assert got["f_straddle_pct"] != pytest.approx(base["f_straddle_pct"])
    # the 09:20 bar is not
    _same(base, _row(_shift_entry(inputs, d, 5, lambda c: c * 1.5), d))
    # the previous session (Friday 1 Mar; Saturday 2 Mar was a special session) is known
    prev = pd.Timestamp("2024-03-02")
    p = dict(inputs)
    fo = inputs["fo"].copy()
    fo.loc[pd.to_datetime(fo["d"]) == prev, "pcr"] *= 2
    p["fo"] = fo
    p["macro"] = dict(inputs["macro"])
    v = inputs["macro"]["india_vix"]
    p["macro"]["india_vix"] = v.where(v.index != prev, v + 5)
    sp = inputs["spot"].copy()
    last = sp.index[sp["ts"] < D][-1]
    sp.loc[last, "c"] *= 1.02
    p["spot"] = sp
    got = _row(p, d)
    assert got["f_pcr"] == pytest.approx(2 * base["f_pcr"])
    assert got["f_vix"] == pytest.approx(base["f_vix"] + 5)
    assert got["f_ret_1d"] != pytest.approx(base["f_ret_1d"]) and got["f_gap"] != pytest.approx(base["f_gap"])


@needs_data
def test_build_table_and_row(tmp_path, monkeypatch):
    monkeypatch.setattr(ml, "ML_DIR", tmp_path)
    out = F.build(date(2024, 3, 1), date(2024, 3, 31), log=lambda m: None)
    assert (tmp_path / "features_NIFTY.parquet").exists()
    assert list(out.columns) == ["d", "asof"] + F.KEYS
    assert (out["asof"] == out["d"] + pd.Timedelta(hours=9, minutes=20)).all()
    assert out["d"].min() >= pd.Timestamp("2024-03-01") and out["d"].max() <= pd.Timestamp("2024-03-31")
    r = F.feature_row(date(2024, 3, 28))
    assert r["f_is_expiry"] == 1.0 and r["f_dte"] == 0.0
    t = F.table()
    assert len(t) == len(out)
