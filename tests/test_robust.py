"""Robustness statistics against cases with a known answer."""
import numpy as np
import pandas as pd

from fnolab.backtest import robust

RNG = np.random.default_rng(11)


def test_bootstrap_separates_edge_from_noise():
    edge = RNG.normal(400, 2000, 750)      # daily Sharpe 0.2: a strong edge
    noise = RNG.normal(0, 2000, 750)
    b_edge, b_noise = robust.bootstrap(edge, 250000), robust.bootstrap(noise, 250000)
    assert b_edge["net_pnl"][0] > 0 and b_edge["prob_loss"] < 0.01
    assert b_noise["net_pnl"][0] < 0 < b_noise["net_pnl"][2] and 0.2 < b_noise["prob_loss"] < 0.8
    assert b_edge["max_drawdown"][2] < b_edge["max_drawdown"][0] <= 0   # severe is more negative than mild
    assert robust.bootstrap(edge[:30]) == {}


def test_block_bootstrap_keeps_streaks():
    # strongly autocorrelated losses: block resampling must show deeper drawdowns than an iid shuffle would
    x = np.repeat(RNG.normal(0, 1000, 150), 5)
    blocky = robust.bootstrap(x)["drawdown_95"]
    shuffled = np.percentile([robust._max_dd(RNG.permutation(x)[None, :])[0] for _ in range(400)], 5)
    assert blocky < shuffled


def test_psr_and_deflation():
    x = RNG.normal(150, 2000, 500)
    psr = robust.probabilistic_sharpe(x)
    assert 0.8 < psr < 1.0
    few = robust.deflated_sharpe(x, RNG.normal(0, 0.05, 5))["dsr"]
    many = robust.deflated_sharpe(x, RNG.normal(0, 0.05, 200))["dsr"]
    assert many < few < psr  # more trials -> higher bar -> lower probability


def test_pbo_noise_vs_real_edge():
    idx = pd.date_range("2024-01-01", periods=480, freq="B")
    noise = pd.DataFrame(RNG.normal(0, 1000, (480, 12)), index=idx, columns=[str(i) for i in range(12)])
    assert robust.pbo(noise)["splits"] == 70
    many = [robust.pbo(pd.DataFrame(np.random.default_rng(k).normal(0, 1000, (480, 12))))["pbo"] for k in range(30)]
    assert 0.35 < np.mean(many) < 0.6                           # pure noise: a coin toss on average, noisy per sample
    real = noise.copy()
    real["3"] += 400                                            # one setting with a genuine edge
    assert robust.pbo(real)["pbo"] < 0.1
    assert robust.pbo(noise.iloc[:, :3]) is None                # too few settings
    f = robust.sweep_robustness(real, "3")
    assert [x["level"] for x in f] == ["good", "good"]
    assert all(x["level"] != "good" for x in robust.sweep_robustness(noise, "0"))
