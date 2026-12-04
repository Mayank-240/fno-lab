"""Participant-wise open interest: parsing, derived columns and the API."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from fnolab.data import participants

SAMPLE = '''""Participant wise Open Interest (no. of contracts) in Equity Derivatives as on Dec 04, 2026"",,,,,,,,,,,,,,
Client Type,Future Index Long,Future Index Short,Future Stock Long,Future Stock Short       ,Option Index Call Long,Option Index Put Long,Option Index Call Short,Option Index Put Short,Option Stock Call Long,Option Stock Put Long,Option Stock Call Short,Option Stock Put Short,Total Long Contracts      ,Total Short Contracts
Client,156942,84536,3151704,248359,3513451,3269851,3559405,3583169,1969228,728315,1031897,879379,12789491,9386745
DII,50373,29109,330888,4450881,11250,48619,1906,2444,3411,42911,393457,16145,487452,4893942
FII,41451,130657,3487541,2565785,587271,792422,685273,600361,203587,253085,281946,205280,5365357,4469303
Pro,39050,43514,700028,405136,1101446,1031713,966833,956632,862734,857495,1331660,781002,4592466,4484777
TOTAL,287816,287816,7670161,7670161,5213417,5142606,5213417,5142606,3038960,1881806,3038960,1881806,23234766,23234766
'''


def test_parse_real_layout():
    df = participants.parse(SAMPLE, date(2026, 12, 4))
    assert list(df["who"]) == ["Client", "DII", "FII", "Pro"]          # the TOTAL row is dropped
    fii = df[df["who"] == "FII"].iloc[0]
    assert fii["fut_idx_long"] == 41451 and fii["fut_idx_short"] == 130657
    assert fii["fut_stk_short"] == 2565785                             # header with trailing spaces still maps
    assert fii["opt_idx_put_long"] == 792422 and fii["opt_idx_call_short"] == 685273
    # longs equal shorts across participants, as the file's TOTAL row says
    assert df["fut_idx_long"].sum() == df["fut_idx_short"].sum() == 287816


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    days = pd.bdate_range("2025-01-01", periods=300)
    rows = []
    for i, d in enumerate(days):
        for who, long_ in (("FII", 1000 + 10 * i), ("Client", 5000 - 5 * i), ("Pro", 800), ("DII", 300)):
            rows.append({"d": d, "who": who, "fut_idx_long": long_, "fut_idx_short": 2000, "fut_stk_long": 1, "fut_stk_short": 1,
                         "opt_idx_call_long": 100 + i, "opt_idx_call_short": 100, "opt_idx_put_long": 50, "opt_idx_put_short": 50 + 2 * i,
                         "opt_stk_call_long": 0, "opt_stk_put_long": 0, "opt_stk_call_short": 0, "opt_stk_put_short": 0})
    f = tmp_path / "participants.parquet"
    pd.DataFrame(rows).to_parquet(f, index=False)
    monkeypatch.setattr(participants, "table_file", lambda: f)
    participants.table.cache_clear()
    yield days
    participants.table.cache_clear()


def test_derived_columns(synthetic):
    t = participants.table()
    fii = t[t["who"] == "FII"].reset_index(drop=True)
    last = fii.iloc[-1]
    assert last["net_fut_idx"] == 1000 + 10 * 299 - 2000
    assert last["net_fut_idx_chg1"] == 10 and last["net_fut_idx_chg5"] == 50
    assert last["net_idx_calls"] == 299 and last["net_idx_puts"] == -2 * 299
    assert last["ls_ratio"] == pytest.approx(3990 / 2000) and last["long_share"] == pytest.approx(3990 / 5990 * 100)
    assert last["long_share_pctile"] == 100.0                           # rising every day: above all of the past year
    assert np.isnan(fii.iloc[30]["long_share_pctile"])                  # too little history
    client = t[t["who"] == "Client"].iloc[-1]
    assert client["long_share_pctile"] == 0.0
    # the percentile uses only earlier sessions: changing the future must not change today's value
    assert fii.iloc[200]["long_share_pctile"] == 100.0


def test_findings_and_api(synthetic):
    f = participants.findings(participants.table())
    heads = " | ".join(x["headline"] for x in f)
    assert "Foreign investors (FII)" in heads and "more long than on 100% of their own days" in heads
    assert "Clients" in heads and "more short than on 100% of their own days" in heads
    assert f[-1]["level"] == "info" and "not a tested signal" in f[-1]["headline"]
    assert all(set(x) == {"level", "headline", "rule"} for x in f)
    import json

    from fastapi.testclient import TestClient

    from fnolab.api.app import app

    r = TestClient(app).get("/api/participants?days=60")
    assert r.status_code == 200
    body = json.loads(r.text, parse_constant=lambda t: (_ for _ in ()).throw(AssertionError(t)))   # strict JSON, no NaN
    assert len(body["history"]) == 60 and {"net_FII", "share_Client"} <= set(body["history"][0])
    assert len(body["today"]) == 4 and body["sessions"] == 300 and body["findings"]


def test_api_says_when_there_is_no_data(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from fnolab.api.app import app

    monkeypatch.setattr(participants, "table_file", lambda: tmp_path / "missing.parquet")
    participants.table.cache_clear()
    assert TestClient(app).get("/api/participants").status_code == 409
    participants.table.cache_clear()


def test_ingest_skips_known_gaps_and_does_not_refetch(tmp_path, monkeypatch):
    monkeypatch.setattr(participants, "raw_dir", lambda: tmp_path / "raw")
    monkeypatch.setattr(participants, "table_file", lambda: tmp_path / "t.parquet")
    calls = []

    class Resp:
        def __init__(self, code, content=b""):
            self.status_code, self.content = code, content

    class Sess:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get(self, url, **kw):
            calls.append(url)
            return Resp(404) if "02012026" in url else Resp(200, SAMPLE.encode())

    monkeypatch.setattr(participants.requests, "Session", Sess)
    monkeypatch.setattr(participants.time, "sleep", lambda s: None)
    days = [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 5), date(2026, 3, 2)]
    c = participants.ingest(log=lambda m: None, sessions=days)
    assert c["new"] == 3 and c["none"] == 1 and len(calls) == 4
    assert len(pd.read_parquet(tmp_path / "t.parquet")) == 12
    calls.clear()
    c = participants.ingest(log=lambda m: None, sessions=days + [date(2026, 3, 2) + timedelta(days=1)])
    assert len(calls) == 1 and "03032026" in calls[0]                   # held files and the known gap are not requested again
    participants.table.cache_clear()
