"""Futures-and-options signals and option-chain levels, on hand-made data (plus a smoke test on real data if present)."""
import numpy as np
import pandas as pd
import pytest

from fnolab import config
from fnolab.analysis import levels as lv
from fnolab.analysis import signals, stock
from fnolab.analysis import signals_fo as sf

FO_COLS = ("fut_oi", "fut_px", "pcr", "put_oi", "call_oi", "atm_iv")


def frame(n, **cols):
    """A frame like signals.frame(): flat prices, F&O columns NaN unless given."""
    idx = pd.bdate_range("2024-01-01", periods=n, name="d")
    f = pd.DataFrame({"o": 100.0, "h": 100.0, "l": 100.0, "c": 100.0, "volume": 1e5, "turnover": 1e7,
                      "ret": np.r_[np.nan, np.zeros(n - 1)], "bench_o": 1e3, "bench_c": 1e3}, index=idx)
    for c in FO_COLS:
        f[c] = np.nan
    for k, v in cols.items():
        f[k] = np.asarray(v, float)
    return f


def run(key, f, **params):
    sig = signals.REGISTRY[key]
    p = signals.clean_params(sig, params)
    return pd.Series(sig.fn(f, **p), index=f.index).astype(float).to_numpy()


def eq(a, b):
    """Elementwise equality treating NaN == NaN."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


N = np.nan


def test_all_registered_with_the_right_metadata():
    want = {"long_buildup": "up", "short_buildup": "down", "short_covering": "up", "long_unwinding": "down",
            "pcr_high": None, "pcr_low": None, "pcr_jump": None, "iv_rank_high": None, "iv_rank_low": None,
            "iv_above_realised": None, "iv_below_realised": None, "oi_surge": None}
    for k, e in want.items():
        s = signals.REGISTRY[k]
        assert s.needs == "fo" and s.group == "Futures and options" and s.expect == e, k
        assert s.describe and s.label[0].isupper()
    assert signals.clean_params(signals.REGISTRY["long_buildup"], None) == {"days": 5, "oi_pct": 3.0}
    assert signals.clean_params(signals.REGISTRY["long_buildup"], {"oi_pct": 2.5}) == {"days": 5, "oi_pct": 2.5}


# ---------------------------------------------------------------- build-up

def test_buildup_quadrants_and_boundary():
    # rows 5..9 are each compared with a row of 100s five sessions earlier (rows 0..4 have nothing to compare with)
    px = [100] * 5 + [110, 90, 110, 90, 100]
    oi = [100] * 5 + [126, 126, 74, 74, 126]
    f = frame(10, fut_px=px, fut_oi=oi)
    p = dict(days=5, oi_pct=25)  # 25% is exact in binary: 125/100 is not above it, 126/100 is
    assert eq(run("long_buildup", f, **p), [N] * 5 + [1, 0, 0, 0, 0])
    assert eq(run("short_buildup", f, **p), [N] * 5 + [0, 1, 0, 0, 0])
    assert eq(run("short_covering", f, **p), [N] * 5 + [0, 0, 1, 0, 0])
    assert eq(run("long_unwinding", f, **p), [N] * 5 + [0, 0, 0, 1, 0])  # row 9: flat price -> none of the four
    # OI change exactly +25% / -25% is not "more than" 25%
    edge = frame(7, fut_px=[100] * 5 + [110, 90], fut_oi=[100] * 5 + [125, 75])
    assert eq(run("long_buildup", edge, **p), [N] * 5 + [0, 0])
    assert eq(run("long_unwinding", edge, **p), [N] * 5 + [0, 0])
    assert eq(run("long_buildup", edge, days=5, oi_pct=24.5), [N] * 5 + [1, 0])
    assert eq(run("long_unwinding", edge, days=5, oi_pct=24.5), [N] * 5 + [0, 1])


def test_buildup_is_unknown_before_fo_history_and_across_gaps():
    px = [N] * 10 + [100, 100, 100, 100, 100, 110, 110, N, 110, 110, 110, 110, 120]
    oi = [N] * 10 + [100] * 5 + [150] * 8
    s = run("long_buildup", frame(len(px), fut_px=px, fut_oi=oi))
    assert np.isnan(s[:15]).all()           # no F&O data, then not yet 5 sessions of it
    # 17: today's price missing; 20, 21: price flat over 5 sessions; 22: price 5 sessions ago missing
    assert eq(s[15:], [1, 1, N, 1, 1, 0, 0, N])


def test_buildup_nan_when_price_missing_five_sessions_ago():
    px = [100] * 3 + [N] + [100] * 4 + [120]
    f = frame(9, fut_px=px, fut_oi=[100] * 8 + [150])
    assert eq(run("long_buildup", f), [N] * 5 + [0, 0, 0, N])  # last row compares with the missing day


@pytest.mark.parametrize("px_last,oi_last,expected", [
    (105, 110, "long_buildup"), (95, 110, "short_buildup"), (105, 90, "short_covering"),
    (95, 90, "long_unwinding"), (105, 102, None), (95, 97.5, None),
])
def test_buildup_agrees_with_fo_summary(px_last, oi_last, expected):
    """Default parameters on the last row give the same answer as stock.fo_summary on the same numbers."""
    # the reference row (5 sessions before the last) is 100 for both
    px = np.array([97, 103, 98, 101, 100, 99, 100, 102, 98, px_last], float)
    oi = np.array([90, 95, 99, 104, 100, 96, 101, 103, 97, oi_last], float)
    f = frame(len(px), fut_px=px, fut_oi=oi, pcr=0.8, atm_iv=20)
    fo = pd.DataFrame({"d": f.index, "fut_px": px, "fut_oi": oi, "lot": 500, "pcr": 0.8, "atm_iv": 20.0})
    text = stock.fo_summary(fo)["buildup"]
    names = {"long_buildup": "long build-up", "short_buildup": "short build-up",
             "short_covering": "short covering", "long_unwinding": "long unwinding"}
    for key, words in names.items():
        on = run(key, f)[-1] == 1
        assert on == (key == expected), key
        assert on == (text is not None and text.startswith(words)), key
    assert (text is None) == (expected is None)


# ---------------------------------------------------------------- put/call ratio

def test_pcr_levels_with_boundary():
    f = frame(5, pcr=[N, 1.25, 1.5, 0.5, 0.25])
    assert eq(run("pcr_high", f, level=1.25), [N, 0, 1, 0, 0])
    assert eq(run("pcr_low", f, level=0.5), [N, 0, 0, 0, 1])
    assert eq(run("pcr_high", frame(3, pcr=[1.2, 1.3, 1.31])), [0, 0, 1])   # default 1.3
    assert eq(run("pcr_low", frame(3, pcr=[0.59, 0.6, 0.7])), [1, 0, 0])    # default 0.6


def test_pcr_jump():
    pcr = [N, 0.5, 0.5, 0.5, 0.625, 0.75, 0.5]
    f = frame(len(pcr), pcr=pcr)
    # 2-session change: 0.625/0.5 = +25% exactly (not more than 25), 0.75/0.5 = +50%
    assert eq(run("pcr_jump", f, days=2, rise_pct=25), [N, N, N, 0, 0, 1, 0])
    # default 5 sessions: unknown until 5 sessions of history, and the first known compares with a missing value
    assert eq(run("pcr_jump", f), [N] * 6 + [0])


# ---------------------------------------------------------------- implied volatility

def test_iv_percentile_needs_60_readings_and_counts_strictly_below():
    iv = np.arange(1.0, 101.0)
    r = sf.iv_percentile(pd.Series(iv), 252)
    assert np.isnan(r[:59]).all()
    assert r[59] == pytest.approx(59 / 60 * 100)           # 59 of 60 readings below today
    f = frame(100, atm_iv=iv)
    assert eq(run("iv_rank_high", f, days=60, pct=98)[58:62], [N, 1, 1, 1])
    assert eq(run("iv_rank_low", f, days=60, pct=20)[58:62], [N, 0, 0, 0])
    down = frame(100, atm_iv=iv[::-1])                       # each day a new low: 0% below
    assert eq(run("iv_rank_low", down, days=60, pct=1)[58:62], [N, 1, 1, 1])
    # ties count as not below: a flat series is at the 0th percentile
    assert run("iv_rank_low", frame(70, atm_iv=np.full(70, 20.0)))[-1] == 1


def test_iv_percentile_window_and_gaps():
    iv = np.r_[np.full(10, np.nan), np.arange(1.0, 81.0)]   # F&O starts at position 10
    iv[40] = np.nan
    # every 60-session window holding the gap has only 59 readings, so with N=60 nothing is known in this series
    assert sf.iv_percentile(pd.Series(iv), 60).isna().all()
    r = sf.iv_percentile(pd.Series(iv), 70)
    assert r[:70].isna().all()                    # window ending at 69 holds 59 readings
    assert r[70] == pytest.approx(59 / 60 * 100)  # 60 readings, all but today below today
    s = run("iv_rank_high", frame(len(iv), atm_iv=iv), days=70, pct=80)
    assert np.isnan(s[69]) and s[70] == 1


def test_iv_percentile_matches_fo_summary():
    rng = np.random.default_rng(7)
    iv = 25 + rng.normal(0, 4, 400)
    fo = pd.DataFrame({"d": pd.bdate_range("2024-01-01", periods=400), "atm_iv": iv, "lot": 1, "pcr": 1.0,
                       "fut_oi": 1.0, "fut_px": 1.0})
    for end in (61, 100, 252, 300, 400):
        want = stock.fo_summary(fo.iloc[:end])["iv_percentile_1y"]
        got = sf.iv_percentile(pd.Series(iv[:end]), 252).iloc[-1]
        assert got == pytest.approx(want), end


def test_iv_versus_realised():
    n = 30
    ret = np.r_[np.nan, np.tile([0.01, -0.01], 15)[:n - 1]]
    rv = pd.Series(ret).rolling(20).std().to_numpy() * np.sqrt(252) * 100
    iv = np.full(n, np.nan)
    iv[20:] = rv[20:] + 5
    iv[22], iv[23] = rv[22] + 5 + 1e-6, rv[23] + 5 - 1e-6
    iv[24], iv[25] = rv[24] - 1e-6, rv[25] - 3 + 1e-6
    f = frame(n, atm_iv=iv)
    f["ret"] = ret
    above = run("iv_above_realised", f)
    assert np.isnan(above[:20]).all()                     # realised needs 20 returns; the first return is day 1
    assert above[22] == 1 and above[23] == 0 and above[24] == 0
    below = run("iv_below_realised", f)
    assert np.isnan(below[:20]).all()
    assert below[22] == 0 and below[24] == 1 and below[25] == 1
    assert run("iv_below_realised", f, gap=3)[25] == 0      # just under 3 points short is not more than 3
    assert run("iv_below_realised", f, gap=2.5)[25] == 1


# ---------------------------------------------------------------- open-interest surge

def test_oi_surge_excludes_today_from_the_average():
    oi = np.r_[np.full(20, 100.0), 130, 129, N, 200]
    f = frame(len(oi), fut_oi=oi)
    s = run("oi_surge", f)
    assert np.isnan(s[:20]).all()          # needs 20 previous sessions
    assert s[20] == 1                      # 130 is exactly 30% above 100: "at least"
    assert s[21] == 0                      # average of 19x100 and 130 = 101.5; 129 < 131.95
    assert np.isnan(s[22]) and np.isnan(s[23])  # today missing; then a missing day inside the average


# ---------------------------------------------------------------- levels: pure arithmetic

def chain(rows):
    return pd.DataFrame(rows, columns=["strike", "cp", "oi", "chg_oi", "volume"])


def test_max_pain_by_hand():
    # strikes 90/100/110; calls 5/10/30, puts 20/10/0
    # pain(90)  = puts above: 10*(100-90) = 100
    # pain(100) = calls below: 5*(100-90) = 50 ; puts above: 0*(110-100) = 0        -> 50
    # pain(110) = calls below: 5*20 + 10*10 = 200
    c = chain([(90, "CE", 5, 0, 1), (100, "CE", 10, 0, 1), (110, "CE", 30, 0, 1),
               (90, "PE", 20, 0, 3), (100, "PE", 10, 0, 3), (110, "PE", 0, 0, 3)])
    out = lv.compute(c, spot=101, lot=1)
    assert out["max_pain"] == 100
    assert out["pcr_oi"] == pytest.approx(30 / 45) and out["pcr_volume"] == pytest.approx(3.0)
    assert lv.max_pain(np.array([90, 100, 110]), np.array([5, 10, 30]), np.array([20, 10, 0])) == 100


def test_max_pain_counts_one_sided_strikes_and_breaks_ties():
    # a 110 put with no 110 call quoted (stock.option_chain would drop that strike):
    # pain(90) = 1000*20 = 20000 ; pain(100) = 1*10 + 1000*10 = 10010 ; pain(110) = 1*20 + 1*10 = 30
    c = chain([(90, "CE", 1, 0, 0), (90, "PE", 1, 0, 0), (100, "CE", 1, 0, 0), (110, "PE", 1000, 0, 0)])
    assert lv.compute(c, 95, 1)["max_pain"] == 110
    assert lv.compute(c[c["strike"] < 110], 95, 1)["max_pain"] == 90   # without that strike the answer differs
    # pain(90) = 10*20 = 200 = pain(110): an exact tie goes to the strike nearest spot, then the lower one
    assert lv.max_pain(np.array([90, 110]), np.array([10, 0]), np.array([0, 10]), spot=108) == 110
    assert lv.max_pain(np.array([90, 110]), np.array([10, 0]), np.array([0, 10]), spot=92) == 90
    assert lv.max_pain(np.array([90, 110]), np.array([10, 0]), np.array([0, 10]), spot=100) == 90


def test_walls_and_band():
    rows = []
    for k, coi, poi in [(80, 0, 50), (90, 5, 40), (95, 1, 60), (100, 20, 30), (105, 70, 5), (110, 70, 1),
                        (120, 90, 0), (130, 10, 0), (200, 999, 0)]:
        rows += [(k, "CE", coi, coi // 10, 0), (k, "PE", poi, -poi, 0)]
    out = lv.compute(chain(rows), spot=100, lot=1)
    # calls at or above 100: 200 (999), 120 (90), then 105 and 110 tie at 70 -> nearer spot (105)
    assert [w["strike"] for w in out["call_walls"]] == [200, 120, 105]
    assert out["call_walls"][1] == {"strike": 120.0, "oi": 90.0, "oi_change": 9.0, "distance_pct": pytest.approx(20.0)}
    # puts at or below 100: 95 (60), 80 (50), 90 (40); 100 (30) is fourth
    assert [w["strike"] for w in out["put_walls"]] == [95, 80, 90]
    assert out["put_walls"][1]["distance_pct"] == pytest.approx(-20.0) and out["put_walls"][1]["oi_change"] == -50
    # by_strike: within +-15% of 100
    assert [r["strike"] for r in out["by_strike"]] == [90, 95, 100, 105, 110]
    assert out["by_strike"][2] == {"strike": 100.0, "call_oi": 20.0, "put_oi": 30.0, "call_oi_change": 2.0,
                                   "put_oi_change": -30.0}
    assert any("not a" in n and "forecast" in n for n in out["notes"])
    assert out["total_oi_lots"] == 1451 and any("small" in n for n in out["notes"])  # 1,451 lots < 5,000


def test_walls_fewer_than_three_and_zero_oi_ignored():
    c = chain([(100, "CE", 0, 0, 0), (110, "CE", 5, 0, 0), (90, "PE", 0, 0, 0)])
    out = lv.compute(c, spot=100, lot=1)
    assert [w["strike"] for w in out["call_walls"]] == [110] and out["put_walls"] == []
    assert out["pcr_oi"] == 0.0 and out["pcr_volume"] is None


def test_small_oi_note_uses_lots():
    c = chain([(100, "CE", 3_000 * 50, 0, 0), (100, "PE", 1_000 * 50, 0, 0)])
    assert any("small" in n for n in lv.compute(c, 100, 50)["notes"])          # 4,000 lots
    c = chain([(100, "CE", 4_000 * 50, 0, 0), (100, "PE", 1_000 * 50, 0, 0)])
    assert not any("small" in n for n in lv.compute(c, 100, 50)["notes"])      # 5,000 lots


# ---------------------------------------------------------------- real data, when present

@pytest.mark.skipif(not any((config.EOD_DIR / "fo").glob("*.parquet")), reason="no F&O data")
@pytest.mark.parametrize("symbol", ["RELIANCE", "NIFTY"])
def test_levels_on_real_data(symbol):
    out = lv.levels(symbol)
    assert out is not None
    ks = [r["strike"] for r in out["by_strike"]]  # listed strikes within 15% of spot
    assert out["pcr_oi"] > 0 and out["max_pain"] in ks
    assert all(w["strike"] >= out["spot"] for w in out["call_walls"])
    assert all(w["strike"] <= out["spot"] for w in out["put_walls"])


@pytest.mark.skipif(not any((config.EOD_DIR / "fo").glob("*.parquet")), reason="no F&O data")
def test_levels_none_without_options_and_given_day():
    assert lv.levels("NO_SUCH_SYMBOL") is None
    first = lv.levels("RELIANCE", on="2024-01-01")   # first day of the F&O file
    assert first is not None and first["date"] == pd.Timestamp("2024-01-01") and first["expiry"] >= first["date"]
    assert lv.levels("RELIANCE", on="2024-01-06") is None   # a Saturday
