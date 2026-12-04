"""Corporate actions: the purpose parser, and adjustment checked against known events."""
import pandas as pd
import pytest

from fnolab import config
from fnolab.analysis import prices
from fnolab.data import actions

have_actions = pytest.mark.skipif(not (config.EOD_DIR / "actions.parquet").exists() or not prices.have_eod(),
                                  reason="NSE daily data or corporate actions not downloaded")


@pytest.mark.parametrize("text,factor,dividend,kind", [
    ("BONUS 1:1", 0.5, 0, "bonus"),
    ("BONUS- 1:2", 2 / 3, 0, "bonus"),
    ("BONUS 5:1", 1 / 6, 0, "bonus"),
    ("FVSPLT FRM RS 10 TO RE 1", 0.1, 0, "split"),
    ("FV SPLT FRM RS 5 TO RE 1", 0.2, 0, "split"),
    ("INTDIV - RS 5.50 PER SH", 1, 5.5, "dividend"),
    ("AGM/DIV - RS 17.50 PERSH", 1, 17.5, "dividend"),
    ("DIV-RS 2 + SPL DIV-RS 3", 1, 5, "dividend"),
    ("DIV/DISTRIBN - RS 3.5", 1, 3.5, "dividend"),
    ("DIV - 2.4 RS PER SH", 1, 2.4, "dividend"),
    ("BONUS 1:1/DIV - RS 5", 0.5, 5, "bonus+dividend"),
    ("FVSPLT FRM RS 10 TO RS 2/INT DIV - RE 1 PER SH", 0.2, 1, "split+dividend"),
    ("RGHTS 119:758 PRM RS 218", 1, 0, "rights"),      # the rights premium is not a dividend
    ("RGHTS 1:5 PRM RS 20/DIV - RS 2", 1, 2, "dividend+rights"),
    ("DEMERGER", 1, 0, "demerger"),
    ("INTEREST PAYMENT", 1, 0, ""),
    ("EGM", 1, 0, ""),
    ("BUY BACK", 1, 0, ""),
])
def test_parse_purpose(text, factor, dividend, kind):
    f, d, k = actions.parse_purpose(text)
    assert f == pytest.approx(factor) and d == pytest.approx(dividend) and k == kind


@have_actions
@pytest.mark.parametrize("symbol,day,factor", [("RELIANCE", "2024-10-28", 0.5), ("NESTLEIND", "2024-01-05", 0.1),
                                               ("WIPRO", "2024-12-03", 0.5), ("HAL", "2023-09-28", 0.5)])
def test_known_actions_come_from_the_exchange_file(symbol, day, factor):
    h = prices.history(symbol)
    row = h[h["d"] == day].iloc[0]
    assert row["action_factor"] == pytest.approx(factor) and row["action_source"] == "official"
    # the adjusted series has no cliff on the ex-date
    assert abs(row["ret"]) < 0.12


@have_actions
def test_crash_days_are_not_mistaken_for_bonuses():
    # 21 Nov 2024: Adani stocks opened ~17-20% down on news. No corporate action; must stay unadjusted.
    h = prices.history("ADANIGREEN")
    row = h[h["d"] == "2024-11-21"].iloc[0]
    assert row["action_factor"] == 1 and row["ret"] < -0.15


@have_actions
def test_unlisted_deep_split_is_still_inferred():
    # Shriram Finance's 5-for-1 split is absent from the exchange file; the gap inference must catch it.
    h = prices.history("SHRIRAMFIN")
    row = h[h["d"] == "2025-01-10"].iloc[0]
    assert row["action_factor"] == pytest.approx(0.2) and row["action_source"] == "inferred"


@have_actions
def test_total_return_adds_dividends_and_price_series_is_unchanged_in_meaning():
    h = prices.history("ITC")
    assert h["adj_c"].iloc[-1] == h["c"].iloc[-1] and h["adj_tr"].iloc[-1] == pytest.approx(h["c"].iloc[-1])
    y = h.iloc[-252:]
    price_ret = y["adj_c"].iloc[-1] / y["adj_c"].iloc[0] - 1
    total_ret = y["adj_tr"].iloc[-1] / y["adj_tr"].iloc[0] - 1
    assert y["dividend"].sum() > 0 and total_ret > price_ret
    # one dividend day by hand: total return = (close + dividend) / previous close - 1
    i = h.index[h["dividend"] > 0][-1]
    assert h.at[i, "action_factor"] == 1
    assert h.at[i, "tr_ret"] == pytest.approx((h.at[i, "c"] + h.at[i, "dividend"]) / h.at[i - 1, "c"] - 1)
    assert h.at[i, "ret"] == pytest.approx(h.at[i, "c"] / h.at[i - 1, "c"] - 1)


@have_actions
def test_demerger_is_named_not_adjusted_and_override_applies():
    g = prices.suspicious_gaps(prices.history("SIEMENS"))
    assert "DEMERGER" in g[g["d"] == "2025-04-07"]["note"].iloc[0]
    h = prices.history("360ONE")
    assert h[h["d"] == "2023-03-02"].iloc[0]["action_source"] == "override"


def test_adjust_without_any_actions_file(monkeypatch):
    """Outside coverage (or with no file at all) every clean ratio is inferred, as before."""
    monkeypatch.setattr(prices, "_actions", lambda: ({}, None, None))
    monkeypatch.setattr(prices, "_overrides", lambda: {})
    d = pd.date_range("2020-01-01", periods=6, freq="B")
    df = pd.DataFrame({"d": d, "o": [100, 101, 102, 20.5, 21, 21], "c": [100, 101, 102, 20.6, 21, 21.5],
                       "h": 0.0, "l": 0.0, "volume": 1, "turnover": 1.0})
    h = prices.adjust(df, "X")
    assert h["action_factor"].tolist() == [1, 1, 1, 0.2, 1, 1] and h["action_source"].iloc[3] == "inferred"
    assert h["adj_c"].iloc[0] == pytest.approx(20.0) and (h["dividend"] == 0).all()
    assert h["tr_ret"].iloc[3] == pytest.approx(h["ret"].iloc[3])


def test_reference_files_parse_and_sensex_lot():
    from datetime import date

    from fnolab.reference import rules

    c = rules.trade_charges("NSE", "OPT", -1, 100.0, 50, date(2022, 6, 1))
    assert c["exchange"] == pytest.approx(5000 * 0.0005)          # 0.05% before the 2023 increase
    assert rules.trade_charges("NSE", "OPT", 1, 100.0, 50, date(2024, 6, 1))["exchange"] == pytest.approx(5000 * 0.000495)
    assert rules.trade_charges("BSE", "OPT", 1, 100.0, 20, date(2026, 6, 1))["exchange"] == pytest.approx(2000 * 0.000325)
    assert rules.lot_size("NIFTY", date(2021, 6, 24))[0] == 75 and rules.lot_size("NIFTY", date(2021, 7, 1))[0] == 50
    assert rules.lot_size("SENSEX", date(2026, 1, 8))[0] == 20
    assert rules.events()  # events.yaml parses
