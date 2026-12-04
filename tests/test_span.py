"""SPAN file parsing and arithmetic on a tiny hand-made file."""
import io
import zipfile

import pandas as pd
import pytest

from fnolab.data import span

RA = lambda vals, d: "<ra><r>1</r>" + "".join(f"<a>{v}</a>" for v in vals) + f"<d>{d}</d></ra>"
FUT1 = [0, 0, -80, -80, 80, 80, -160, -160, 160, 160, -240, -240, 240, 240, -168, 168]
CALL = [-5, 5, -40, -30, 30, 20, -90, -75, 50, 35, -150, -130, 60, 40, -110, 20]   # long call: loses when price falls
XML = f"""<?xml version="1.0"?><spanFile><pointInTime><clearingOrg><exchange>
<phyPf><pfId>1</pfId><pfCode>ABC</pfCode><phy><cId>1</cId><pe>00000000</pe><p>2400.0</p></phy></phyPf>
<futPf><pfId>2</pfId><pfCode>ABC</pfCode>
 <fut><cId>1</cId><pe>20261229</pe><p>2410.0</p><scanRate><r>1</r><priceScan>240.00</priceScan><volScan>0.05</volScan></scanRate>{RA(FUT1, 1.0)}</fut>
 <fut><cId>2</cId><pe>20270125</pe><p>2420.0</p><scanRate><r>1</r><priceScan>240.00</priceScan><volScan>0.05</volScan></scanRate>{RA(FUT1, 1.0)}</fut>
</futPf>
<oopPf><pfId>3</pfId><pfCode>ABC</pfCode><series><pe>20261229</pe>
 <opt><cId>1</cId><o>C</o><k>2400.00</k><p>60.0</p>{RA(CALL, 0.5)}</opt>
</series></oopPf>
</exchange>
<ccDef><cc>ABC</cc><somTiers><tier><rate><r>1</r><val>0</val></rate></tier></somTiers>
 <dSpread><spread>1</spread><chargeMeth>F</chargeMeth><rate><r>1</r><val>30.0</val></rate>
  <tLeg><cc>ABC</cc><tn>1</tn><rs>A</rs><i>1</i><pe>20261229</pe></tLeg><tLeg><cc>ABC</cc><tn>2</tn><rs>B</rs><i>1</i><pe>20270125</pe></tLeg></dSpread>
</ccDef></clearingOrg></pointInTime></spanFile>"""


@pytest.fixture
def file(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("nsccl.20261204.s.spn", XML)
    params, con, spr = span.parse(buf.getvalue(), True)
    monkeypatch.setattr(span, "span_dir", lambda: tmp_path)
    con.to_parquet(tmp_path / "contracts-2026-12-04.parquet", index=False)
    spr.to_parquet(tmp_path / "spreads-2026-12-04.parquet", index=False)
    p = params.copy()
    p.insert(0, "d", pd.Timestamp("2026-12-04"))
    p.to_parquet(tmp_path / "params.parquet", index=False)
    span.clear_cache()
    yield params, con, spr
    span.clear_cache()


def test_parse(file):
    params, con, spr = file
    r = params.iloc[0]
    assert r["symbol"] == "ABC" and r["price_scan"] == 240 and r["vol_scan"] == 0.05 and r["price_scan_pct"] == pytest.approx(10.0)
    assert len(con) == 3 and set(con["kind"]) == {"FUT", "OPT"} and con[con["kind"] == "OPT"].iloc[0]["cp"] == "CE"
    assert list(spr[["leg_a", "leg_b", "rate"]].iloc[0]) == ["20261229", "20270125", 30.0]


def test_span_arithmetic(file):
    e1, e2 = pd.Timestamp("2026-12-29"), pd.Timestamp("2027-01-25")
    leg = lambda cp, q, e=e1, k=0: {"symbol": "ABC", "expiry": e, "strike": k, "cp": cp, "qty": q}
    long_fut = span.exchange_span([leg("FUT", 100)])
    assert long_fut["span"] == 100 * 240                                   # worst scenario for a long: price -3/3
    short_fut = span.exchange_span([leg("FUT", -100)])
    assert short_fut["span"] == 100 * 240                                  # and +3/3 for a short
    cal = span.exchange_span([leg("FUT", -100), leg("FUT", 100, e2)])
    assert cal["by_symbol"][0]["scan_risk"] == 0 and cal["span"] == 100 * 30.0   # arrays cancel; flat calendar charge per unit of delta
    short_call = span.exchange_span([leg("CE", -100, k=2400)])
    assert short_call["by_symbol"][0]["scan_risk"] == 100 * 150            # worst of the negated array
    assert short_call["span"] == 100 * 150 + 100 * 60 and short_call["own_funds"] == 100 * 150   # premium added back / left out
    long_call = span.exchange_span([leg("CE", 100, k=2400)])
    assert long_call["span"] == 0 and long_call["own_funds"] == 0          # scan 60/unit is below the option's own value
    covered = span.exchange_span([leg("FUT", 100), leg("CE", -100, k=2400)])
    assert covered["by_symbol"][0]["scan_risk"] < long_fut["by_symbol"][0]["scan_risk"]
    assert span.exchange_span([leg("PE", -100, k=2400)])["missing"]


def test_scan_ranges_never_same_day(file):
    from datetime import date

    assert span.params_before("ABC", date(2026, 12, 4)) is None
    hit = span.params_before("ABC", date(2026, 12, 5))
    assert hit["price_scan_pct"] == pytest.approx(10.0) and hit["as_of"] == date(2026, 12, 4)


def test_sample_dates():
    from datetime import date

    s = [date(2021, 1, 1), date(2021, 1, 4), date(2021, 2, 1), date(2021, 2, 2), date(2021, 3, 5)]
    assert span.sample_dates(s, date(2021, 1, 2)) == [date(2021, 1, 4), date(2021, 2, 1), date(2021, 3, 5)]
