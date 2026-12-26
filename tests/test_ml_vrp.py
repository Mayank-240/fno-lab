"""Premium-size inputs: priced correctly and never from the session's own day."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fnolab import config
from fnolab.ml import vrp
from fnolab.options import bs


def _rows(days, iv_near=0.15, iv_far=0.20, spot=20000.0):
    out = []
    for d in days:
        for gap, iv in ((1, 0.5), (5, iv_near), (33, iv_far)):
            T = gap / 365
            ce, pe = (float(bs.price(spot, spot, T, iv, c)) for c in (True, False))
            out.append({"d": d, "expiry": d + pd.Timedelta(days=gap), "strike": spot, "u": spot, "ce": ce, "pe": pe})
    return pd.DataFrame(out)


def test_recovers_planted_vols_and_skips_the_last_day():
    days = pd.bdate_range("2024-01-01", periods=5)
    iv = vrp.daily_iv(_rows(days))
    assert np.allclose(iv["v_iv_near"], 15, atol=0.05) and np.allclose(iv["v_iv_far"], 20, atol=0.05)   # not the 1-day 50%
    assert np.allclose(iv["v_slope"], 5, atol=0.1) and (iv["v_days_near"] == 5).all()


def test_row_uses_only_the_previous_days_file():
    days = pd.bdate_range("2024-01-01", periods=12)
    rows = _rows(days)
    fc = pd.Series(10.0, index=days)
    base = vrp.compute(rows, days, fc)
    assert base.iloc[0].isna().all() and base.iloc[1:]["v_iv_near"].notna().all()
    k = 7
    later = rows.copy()
    later.loc[later["d"] >= days[k], ["ce", "pe"]] *= 3.0                    # the session's own file and all later ones
    pd.testing.assert_frame_equal(base.iloc[:k + 1], vrp.compute(later, days, fc).iloc[:k + 1])
    prev = rows.copy()
    prev.loc[prev["d"] == days[k - 1], ["ce", "pe"]] *= 1.5
    assert vrp.compute(prev, days, fc)["v_iv_near"].iloc[k] > base["v_iv_near"].iloc[k]                  # and it does use d-1
    assert base["v_premium"].iloc[k] == pytest.approx(np.log(base["v_iv_near"].iloc[k] / 10.0))


@pytest.mark.skipif(not (Path(config.DATA_DIR) / "ml" / "features_NIFTY.parquet").exists(), reason="features not built")
def test_real_table_is_sane():
    t = vrp.build(log=lambda m: None)
    dev = t[(t["d"] >= "2019-03-01") & (t["d"] <= "2025-12-31")]
    assert dev["v_iv_near"].notna().mean() > 0.98 and dev["v_iv_near"].between(4, 200).all()
    from fnolab.ml import features

    f = features.table().set_index("d")["f_vix"].reindex(dev["d"])
    assert np.corrcoef(dev["v_iv_far"].fillna(dev["v_iv_near"]), f.ffill())[0, 1] > 0.9                    # tracks India VIX
