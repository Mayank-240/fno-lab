"""The signal tester's arithmetic and honesty rules, on made-up price series (no market data needed)."""
import numpy as np
import pandas as pd
import pytest

from fnolab.analysis import signal_test as st
from fnolab.analysis import signals


def make_frame(n=1500, seed=0, drift=0.0003, vol=0.015, bump=None):
    """A random-walk stock. `bump` = (positions, pct) adds that return on each of the 5 sessions after each position."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(drift, vol, n)
    if bump:
        for p in bump[0]:
            ret[p + 1:p + 6] += bump[1]
    c = 100 * np.cumprod(1 + ret)
    o = np.concatenate([[100], c[:-1]]) * (1 + rng.normal(0, 0.002, n))
    bench = 1000 * np.cumprod(1 + rng.normal(0.0003, 0.008, n))
    idx = pd.bdate_range("2019-01-01", periods=n, name="d")
    f = pd.DataFrame({"o": o, "h": np.maximum(o, c) * 1.003, "l": np.minimum(o, c) * 0.997, "c": c,
                      "volume": rng.integers(1e5, 1e6, n).astype(float), "turnover": 1e8, "ret": np.concatenate([[np.nan], c[1:] / c[:-1] - 1]),
                      "bench_o": bench, "bench_c": bench}, index=idx)
    for col in ("fut_oi", "fut_px", "pcr", "put_oi", "call_oi", "atm_iv", "deliv_qty", "deliv_pct"):
        f[col] = np.nan
    # synthetic global/macro columns (fnolab/data/macro.py), from their own generator so the draws above are unchanged
    mr = np.random.default_rng(seed + 7919)
    walk = lambda start, vol: start * np.cumprod(1 + mr.normal(0, vol, n))  # noqa: E731
    for key, start, vol in (("usdinr", 75, 0.004), ("dollar", 110, 0.003), ("sp500", 4000, 0.012), ("nasdaq", 12000, 0.015),
                            ("us_vix", 18, 0.08), ("brent", 80, 0.02), ("wti", 75, 0.02), ("nikkei", 30000, 0.012),
                            ("gold", 50, 0.009), ("india_vix", 15, 0.06)):
        f[f"m_{key}"] = walk(start, vol)
    for key, start, vol in (("us10y", 3.0, 0.05), ("us2y", 3.0, 0.06), ("hy_spread", 4.0, 0.04)):
        f[f"m_{key}"] = start + np.cumsum(mr.normal(0, vol, n))
    for key, src in (("sp500_chg", "sp500"), ("nasdaq_chg", "nasdaq"), ("us_vix_chg", "us_vix"), ("nikkei_chg", "nikkei"),
                     ("india_vix_chg", "india_vix")):
        f[f"m_{key}"] = f[f"m_{src}"].pct_change() * 100
    f["m_fed_target"] = 2.0 + 0.25 * np.cumsum(mr.random(n) < 0.01) - 0.25 * np.cumsum(mr.random(n) < 0.01)
    month = idx.to_period("M")
    monthly = pd.Series(4 + np.cumsum(mr.normal(0, 0.2, month.nunique())), index=month.unique())
    f["m_in_callrate"] = monthly.reindex(month).to_numpy()
    f["m_in_callrate_chg"] = monthly.diff().reindex(month).to_numpy()
    f["m_in_10y"] = f["m_in_callrate"] + 2
    f["m_in_gdp"] = 6.5
    f.iloc[300:320, [f.columns.get_loc(c) for c in f.columns if c.startswith("m_")]] = np.nan  # a gap, as after a stale series
    return f


@pytest.fixture
def fake(monkeypatch):
    """Registers a throwaway signal whose true days are given, and serves a made-up frame for any symbol."""
    state = {}

    def install(f, positions, expect="up"):
        mask = np.zeros(len(f)); mask[list(positions)] = 1
        state["f"] = f
        monkeypatch.setattr(signals, "frame", lambda symbol: state["f"])
        monkeypatch.setitem(signals.REGISTRY, "_t", signals.Signal(
            key="_t", label="test", group=signals.GROUPS[0], describe="", expect=expect,
            fn=lambda fr: pd.Series(mask[:len(fr)], index=fr.index)))
    return install


def test_forward_return_is_next_open_to_close_h_sessions_on():
    f = make_frame(50)
    fwd = st.forward_returns(f, (5,))
    assert fwd["r5"].iloc[10] == pytest.approx(f["c"].iloc[15] / f["o"].iloc[11] - 1)
    assert fwd["b5"].iloc[10] == pytest.approx(f["bench_c"].iloc[15] / f["bench_o"].iloc[11] - 1)
    assert fwd["r5"].iloc[-5:].isna().all()  # no window runs past the data


def test_a_long_run_of_true_days_is_one_event():
    s = pd.Series([np.nan, 0, 1, 1, 1, 0, 1, np.nan, 1, 1])
    assert list(st.onsets(s)) == [2, 6, 8]
    assert list(st.spaced(np.array([2, 6, 8, 30]), 5)) == [2, 8, 30]


def test_parameters_are_bounded_and_unknown_ones_refused():
    sig = signals.REGISTRY["above_average"]
    assert signals.clean_params(sig, None) == {"days": 200}
    assert signals.clean_params(sig, {"days": 50.0}) == {"days": 50}
    for bad in ({"days": 1}, {"days": 10**6}, {"days": "50"}, {"days": True}, {"days": float("nan")}, {"x": 1}):
        with pytest.raises(ValueError):
            signals.clean_params(sig, bad)


def test_too_few_events_gets_no_verdict(fake):
    f = make_frame()
    fake(f, range(100, 100 + 70 * 10, 70))  # ten events
    out = st.run("X", "_t")
    assert out["fires"] == 10
    assert all(h["verdict"]["level"] == "none" for h in out["horizons"])


def test_overlapping_windows_are_not_counted_twice(fake):
    f = make_frame()
    fake(f, range(100, 1400, 10))  # fires every 10 sessions
    by = {h["horizon"]: h["events"] for h in st.run("X", "_t")["horizons"]}
    assert by[5] == 130 and by[20] == 65 and by[60] == 22


def test_a_planted_edge_is_found_and_measured(fake):
    pos = list(range(100, 1400, 25))
    f = make_frame(bump=(pos, 0.01))  # +1% a day for five sessions after each event
    fake(f, pos)
    h5 = st.run("X", "_t")["horizons"][0]
    assert h5["verdict"]["level"] == "good"
    assert 3.0 < h5["edge"] < 6.0 and h5["edge_lo"] > 0  # about 5%, less the share already inside the any-day average
    assert h5["mean"] - h5["any_day_mean"] == pytest.approx(h5["edge"])


def test_a_planted_edge_against_the_usual_reading_is_called_out(fake):
    pos = list(range(100, 1400, 25))
    fake(make_frame(bump=(pos, 0.01)), pos, expect="down")
    v = st.run("X", "_t")["horizons"][0]["verdict"]
    assert v["level"] == "bad" and "opposite" in v["text"]


def test_a_meaningless_signal_is_rarely_given_a_verdict(fake):
    """Random firing days on a strongly rising stock: the any-day yardstick must absorb the drift."""
    flagged = 0
    for seed in range(40):
        f = make_frame(seed=seed, drift=0.001)
        pos = np.sort(np.random.default_rng(1000 + seed).choice(np.arange(50, 1400), 60, replace=False))
        fake(f, pos)
        flagged += st.run("X", "_t")["horizons"][1]["verdict"]["level"] in ("good", "bad")
    assert flagged <= 8  # a 90% interval is wrong about one time in ten; 40 tries should give about 4


def test_average_path_matches_the_table(fake):
    pos = list(range(100, 1400, 70))
    fake(make_frame(), pos)
    out = st.run("X", "_t")
    h5, h60 = out["horizons"][0], out["horizons"][2]
    assert out["path_events"] == h5["events"]
    assert out["path"]["after_signal"].iloc[4] == pytest.approx(h5["mean"], abs=1e-9)
    assert out["path"]["after_signal"].iloc[59] == pytest.approx(h60["mean"], abs=1e-9)  # events here are 70 apart
    assert out["path"]["any_day"].iloc[59] == pytest.approx(h60["any_day_mean"], abs=1e-9)


def test_pooled_groups_same_month_events_and_finds_a_shared_edge(monkeypatch):
    pos = list(range(100, 1400, 25))
    frames = {f"S{i}": make_frame(seed=i, bump=(pos, 0.006)) for i in range(8)}
    mask = np.zeros(1500); mask[pos] = 1
    monkeypatch.setattr(signals, "frame", lambda s: frames[s])
    monkeypatch.setitem(signals.REGISTRY, "_t", signals.Signal(
        key="_t", label="t", group=signals.GROUPS[0], describe="", expect="up", fn=lambda fr: pd.Series(mask, index=fr.index)))
    out = st.pooled(list(frames), "_t")
    h5 = out["horizons"][0]
    assert out["stocks_used"] == 8 and h5["events"] == 8 * len(pos)
    assert h5["months"] <= len(pos) and h5["verdict"]["level"] == "good" and 1.5 < h5["edge"] < 4


def test_no_signal_looks_ahead():
    """Every registered signal: cutting the future off must not change any value already produced."""
    f = make_frame(900, seed=3)
    f["fut_oi"] = np.abs(np.random.default_rng(1).normal(1e6, 2e5, 900)); f["fut_px"] = f["c"] * 1.002
    f["put_oi"], f["call_oi"] = f["fut_oi"] * 0.8, f["fut_oi"]; f["pcr"] = 0.8 + np.random.default_rng(2).normal(0, 0.1, 900)
    f["atm_iv"] = 25 + np.random.default_rng(4).normal(0, 4, 900); f["deliv_pct"] = 40 + np.random.default_rng(5).normal(0, 10, 900)
    f["deliv_qty"] = f["volume"] * f["deliv_pct"] / 100
    for key, sig in signals.REGISTRY.items():
        params = signals.clean_params(sig, None)
        full = pd.Series(sig.fn(f, **params), index=f.index).astype(float)
        cut = pd.Series(sig.fn(f.iloc[:700].copy(), **params), index=f.index[:700]).astype(float)
        pd.testing.assert_series_equal(full.iloc[:700], cut, check_names=False, obj=f"signal {key}")
        assert set(full.dropna().unique()) <= {0.0, 1.0}, key
