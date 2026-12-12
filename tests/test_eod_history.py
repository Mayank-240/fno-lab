"""Older daily files: the pre-2024 F&O layout, index renames, wrong-day guards, and renamed stocks."""
import io
import zipfile
from datetime import date

import pandas as pd
import pytest

from fnolab import config
from fnolab.analysis import prices
from fnolab.data import eod

LEGACY_FO = """INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,
FUTIDX,NIFTY,26-Jul-2012,0,XX,5290,5350,5280,5340,5341,1000,26000.5,20000000,-50000,10-JUL-2012,
FUTSTK,RELIANCE,26-Jul-2012,0,XX,734.25,759.9,734.25,743.9,743.9,4817,17835.21,11773000,-192000,10-JUL-2012,
OPTIDX,NIFTY,26-Jul-2012,5300,CE,90,120,85,110,110,500,13500,3000000,10000,10-JUL-2012,
OPTSTK,RELIANCE,26-Jul-2012,740,PE,12,15,9,10,10.5,20,74.1,50000,2500,10-JUL-2012,
FUTIRD,SOMEBOND,26-Jul-2012,0,XX,1,1,1,1,1,1,1,1,1,10-JUL-2012,
"""


def _zip(path, text):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("x.csv", text)
    return path


def test_legacy_fo_file_maps_to_the_same_columns_as_the_new_one(tmp_path):
    df = eod._parse_fo(_zip(tmp_path / "2012-07-10.zip", LEGACY_FO), date(2012, 7, 10))
    assert list(df["kind"]) == ["IDF", "STF", "IDO", "STO"]           # the interest-rate future is dropped
    fut, opt = df.iloc[1], df.iloc[2]
    assert pd.isna(fut["strike"]) and pd.isna(fut["cp"]) and opt["strike"] == 5300 and opt["cp"] == "CE"
    assert fut["expiry"] == pd.Timestamp("2012-07-26") and fut["settle"] == 743.9
    assert fut["volume"] == 4817 and fut["oi"] == 11773000 and fut["chg_oi"] == -192000
    assert fut["turnover"] == pytest.approx(17835.21 * 1e5)
    assert df["lot"].isna().all() and df["underlying"].isna().all()   # neither is in the old file
    assert str(df["lot"].dtype) == "Int64"                            # same parquet type as the new file's lot


def test_legacy_fo_file_for_another_day_is_refused(tmp_path):
    with pytest.raises(ValueError, match="dated"):
        eod._parse_fo(_zip(tmp_path / "2012-07-11.zip", LEGACY_FO), date(2012, 7, 11))


def test_underlying_is_filled_from_cash_and_index_closes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EOD_DIR", tmp_path)
    (tmp_path / "cm").mkdir(); (tmp_path / "idx").mkdir()
    d = pd.Timestamp("2012-07-10")
    pd.DataFrame({"d": [d, d], "symbol": ["RELIANCE", "RELIANCE"], "series": ["EQ", "BE"], "c": [742.0, 1.0]}).to_parquet(tmp_path / "cm/2012.parquet")
    pd.DataFrame({"d": [d], "index": ["Nifty 50"], "c": [5345.35]}).to_parquet(tmp_path / "idx/2012.parquet")
    df = eod._parse_fo(_zip(tmp_path / "2012-07-10.zip", LEGACY_FO), date(2012, 7, 10))
    out = eod._fill_underlying(df, "2012")
    assert len(out) == len(df)
    assert set(out[out["symbol"] == "RELIANCE"]["underlying"]) == {742.0} and set(out[out["symbol"] == "NIFTY"]["underlying"]) == {5345.35}


def test_old_index_names_become_todays_names(tmp_path):
    assert eod.index_name("S&P CNX Nifty") == eod.index_name("CNX  Nifty ") == eod.index_name("Nifty 50") == "Nifty 50"
    assert eod.index_name("CNX Bank") == "Nifty Bank" and eod.index_name("CNX Finance") == "Nifty Financial Services"
    assert eod.index_name("India VIX") == "India VIX"
    head = "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,Closing Index Value,P/E,P/B,Div Yield\n"
    for stamp in ("10-07-2012", "10/07/2012"):   # both layouts occur
        p = tmp_path / "2012-07-10.csv"
        p.write_text(head + f"S&P CNX Nifty,{stamp},5286.6,5348.55,5284.55,5345.35,17.74,3.06,1.49\n")
        df = eod._parse_idx(p, date(2012, 7, 10))
        assert df["index"].iloc[0] == "Nifty 50" and df["c"].iloc[0] == 5345.35
    with pytest.raises(ValueError, match="dated"):
        eod._parse_idx(p, date(2012, 7, 11))


def test_a_renamed_stock_keeps_its_history(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EOD_DIR", tmp_path)
    (tmp_path / "cm").mkdir()
    days = pd.bdate_range("2020-01-01", periods=40)
    rows = []
    for i, d in enumerate(days):
        rows.append({"d": d, "symbol": "OLDNAME" if i < 20 else "NEWNAME", "series": "EQ", "o": 100.0 + i, "h": 101.0 + i,
                     "l": 99.0 + i, "c": 100.0 + i, "prev_close": 99.0 + i, "volume": 1000, "turnover": 1e5, "isin": "INE000A01011"})
        rows.append({"d": d, "symbol": "OTHER", "series": "EQ", "o": 50.0, "h": 51.0, "l": 49.0, "c": 50.0, "prev_close": 50.0,
                     "volume": 10, "turnover": 500.0, "isin": "INE999Z01010"})
    pd.DataFrame(rows).to_parquet(tmp_path / "cm/2020.parquet")
    for fn in (prices.history, prices._renames, prices._actions):
        fn.cache_clear()
    try:
        assert prices.earlier_names("NEWNAME") == [("OLDNAME", days[20])] and prices.earlier_names("OTHER") == []
        h = prices.history("NEWNAME")
        assert len(h) == 40 and list(h["d"]) == list(days) and h["ret"].iloc[20] == pytest.approx(120 / 119 - 1)
        assert len(prices.history("OLDNAME")) == 20 and len(prices.history("OTHER")) == 40
    finally:
        for fn in (prices.history, prices._renames, prices._actions):
            fn.cache_clear()
