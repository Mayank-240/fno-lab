"""Re-scoring layer on the real stored files: read-only, holdout-safe, 1x costs reproduce the stored net exactly.
Skips cleanly when data/ml is absent."""
import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest

from fnolab import ml
from fnolab.ml import labels, rescore

HAVE = labels.path().exists() and (ml.ML_DIR / "model_results.json").exists()
pytestmark = pytest.mark.skipif(not HAVE, reason="data/ml absent")
PROTECTED = ("trials.sqlite", "model_results.json", "labels_NIFTY.parquet")


def _md5s():
    out = {n: hashlib.md5((ml.ML_DIR / n).read_bytes()).hexdigest() for n in PROTECTED}
    h = hashlib.md5()
    for p in sorted((ml.ML_DIR / "labels_parts").rglob("*")):
        if p.is_file():
            h.update(str(p).encode())
            h.update(p.read_bytes())
    out["labels_parts"] = h.hexdigest()
    return out


@pytest.fixture(scope="module")
def built():
    before_md5, before_n = _md5s(), rescore.registry_readonly()["count"]
    out = rescore.build(log=lambda *_: None, write=False, fw_reps=100, crash_reps=200)
    return out, before_md5, before_n


def test_build_is_read_only(built):
    out, before_md5, before_n = built
    assert rescore.registry_readonly()["count"] == before_n
    assert _md5s() == before_md5
    assert out["registry_count_read"] == before_n


def test_one_x_reproduces_stored_net(built):
    out = built[0]
    t = labels.table()
    t = t[(t["d"] <= pd.Timestamp(ml.DEV_END)) & t["ok"] & t["traded"]]
    for key in labels.TEMPLATES:
        stored = float(t.loc[t["template"] == key, "pnl"].sum())
        c = out["templates"][key]["costs"]["full"]
        assert abs(c["net_flat"]["1x"] - stored) < 1.0, key
        assert abs(c["net_stored"] - stored) < 1.0, key
        assert c["net_flat"]["2x"] < c["net_flat"]["1x"]


def test_reconstruction_reproduces_fills_and_tick_floor_dominates_cheap_legs():
    for key in ("iron_condor", "short_strangle"):
        tr = rescore.reconstruct(rescore.load_trades(key), key)
        side = np.where(tr["side"] == "BUY", 1.0, -1.0)
        s = rescore.FLAT_SLIP_PCT / 100
        fe = rescore._round_tick(tr["raw_entry"] * (1 + side * s))
        assert np.allclose(fe, tr["entry_price"], atol=1e-6)
        slipped = ~tr["exit_reason"].isin(["expiry settlement", "target"])
        fx = np.maximum(rescore._round_tick(tr["raw_exit"] * (1 - side * s)), rescore.TICK)
        assert np.allclose(fx[slipped], tr.loc[slipped, "exit_price"], atol=1e-6)
        cheap_e = tr["raw_entry"] * s < rescore.TICK_FLOOR_TICKS * rescore.TICK
        assert (tr.loc[cheap_e, "tf_unit_entry"] >= tr.loc[cheap_e, "slip_unit_entry"] - 1e-9).all()
        cheap_x = slipped & (tr["raw_exit"] * s < rescore.TICK_FLOOR_TICKS * rescore.TICK)
        assert (tr.loc[cheap_x, "tf_unit_exit"] >= tr.loc[cheap_x, "slip_unit_exit"] - 1e-9).all()
        if key == "iron_condor":
            assert cheap_e.sum() > 0   # the wings are cheap: the comparison is not vacuous


def test_nothing_after_dev_end_is_read(monkeypatch, built):
    real_table, real_parts = labels.table, labels.parts

    def table_plus():
        t = real_table()
        row = t.iloc[[-1]].copy()
        row["d"] = pd.Timestamp("2026-01-05")
        row["pnl"] = 1e9
        return pd.concat([t, row], ignore_index=True)

    def parts_plus(key, kind="trades"):
        tr = real_parts(key, kind)
        if kind != "trades":
            return tr
        row = tr.iloc[[-1]].copy()
        row["entry_time"] = pd.Timestamp("2026-01-05 09:20")
        row["exit_time"] = pd.Timestamp("2026-01-05 15:15")
        return pd.concat([tr, row], ignore_index=True)

    monkeypatch.setattr(labels, "table", table_plus)
    monkeypatch.setattr(labels, "parts", parts_plus)
    assert rescore.load_labels()["d"].max() <= pd.Timestamp(ml.DEV_END)
    assert rescore.load_trades("short_strangle")["entry_time"].max() < pd.Timestamp("2026-01-01")
    text = json.dumps(built[0])
    assert not re.search(r"\b20(2[6-9]|[3-9]\d)-\d\d-\d\d", text)


def test_skips_cleanly_without_data(monkeypatch, tmp_path):
    missing = tmp_path / "nope"
    monkeypatch.setattr(ml, "ML_DIR", missing)
    out = rescore.build(log=lambda *_: None, write=True)
    assert "skipped" in out
    assert not missing.exists()
    assert rescore.registry_readonly() is None
