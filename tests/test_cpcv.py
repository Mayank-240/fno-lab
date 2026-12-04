"""Combinatorial purged cross-validation against cases with a known answer."""
import numpy as np
import pandas as pd

from fnolab.backtest import robust


def _noise(seed, t=480, n=12):
    return pd.DataFrame(np.random.default_rng(seed).normal(0, 1000, (t, n)))


def test_structure_and_recombination():
    c = robust.cpcv(_noise(1), groups=10, test_groups=2)
    assert c["splits"] == 45 and c["paths"] == 9                      # C(10,2) splits; each block tested 9 times
    assert len(c["path_values"]) == 9 and c["split_pnl"][0] <= c["split_pnl"][1] <= c["split_pnl"][2]
    assert robust.cpcv(_noise(1, t=50)) is None and robust.cpcv(_noise(1, n=1)) is None


def test_noise_is_a_coin_toss_on_average_and_noisy_per_sample():
    shares = [robust.cpcv(_noise(k))["split_loss_share"] for k in range(40)]
    assert 0.35 < np.mean(shares) < 0.6
    assert max(shares) - min(shares) > 0.4                            # which is why the rule text warns about single samples


def test_real_edge_is_found_every_time():
    for k in range(10):
        m = _noise(k).to_numpy().copy()
        m[:, 3] += 400
        c = robust.cpcv(pd.DataFrame(m))
        assert c["most_chosen"] == 3 and c["most_chosen_share"] == 1.0
        assert c["path_loss_share"] == 0 and c["split_loss_share"] <= 0.05
    levels = [f["level"] for f in robust.cpcv_findings(c, [f"s{i}" for i in range(12)])]
    assert levels[0] == "good" and levels[-1] == "good"


def test_embargo_removes_training_rows_next_to_test_blocks():
    parts = np.array_split(np.arange(100), 10)                        # blocks of 10 sessions
    plain = robust._train_mask(100, parts, (2, 7), 0)
    assert plain.sum() == 80 and not plain[20:30].any() and not plain[70:80].any()
    emb = robust._train_mask(100, parts, (2, 7), 3)
    assert emb.sum() == 80 - 12                                       # 3 sessions each side of both test blocks
    assert not emb[17:33].any() and emb[16] and emb[33] and not emb[67:83].any()
    edge = robust._train_mask(100, parts, (0, 9), 3)                  # nothing to drop beyond the ends
    assert edge.sum() == 80 - 6 and not edge[:13].any() and not edge[87:].any()
    # and it changes the outcome when the only edge lives next to the test blocks
    m = np.random.default_rng(5).normal(0, 10, (100, 3))
    for g in (2, 7):
        m[parts[g][0] - 3: parts[g][0], 0] += 5000                    # setting 0 shines only just before blocks 2 and 7
    a = robust.cpcv(pd.DataFrame(m), groups=10, embargo=0)
    b = robust.cpcv(pd.DataFrame(m), groups=10, embargo=3)
    assert a["embargo"] == 0 and b["embargo"] == 3 and a["most_chosen_share"] > b["most_chosen_share"]


def test_findings_for_too_little_data():
    assert robust.cpcv_findings(None)[0]["level"] == "info"
