import numpy as np
import pandas as pd
import pytest

from statarb import metrics
from statarb.backtest import Config, run_backtest, signal_path
from statarb.kalman import kalman_hedge
from statarb.selection import benjamini_hochberg, cointegration_pairs, half_life


def synthetic_prices(n=900, seed=0):
    """Two sectors: 'A' contains one genuinely cointegrated pair (A1, A2) plus random walks; 'B' only random walks."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n)
    common = np.cumsum(rng.normal(0, 0.01, n))
    ou = np.zeros(n)
    for t in range(1, n):
        ou[t] = 0.85 * ou[t - 1] + rng.normal(0, 0.01)
    logs = {"A1": 4 + common + ou, "A2": 3.5 + 0.8 * common}
    for k in range(3, 6):
        logs[f"A{k}"] = 4 + np.cumsum(rng.normal(0, 0.012, n))
    for k in range(1, 6):
        logs[f"B{k}"] = 4 + np.cumsum(rng.normal(0, 0.012, n))
    px = pd.DataFrame({k: np.exp(v) for k, v in logs.items()}, index=dates)
    sectors = {k: k[0] for k in px.columns}
    return px, sectors


def test_benjamini_hochberg_textbook_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    # BH at q = 0.05 rejects the two smallest p-values only
    assert benjamini_hochberg(p, 0.05).tolist() == [True, True] + [False] * 8


def test_half_life_of_ar1():
    rng = np.random.default_rng(1)
    phi = 0.9
    s = np.zeros(20000)
    for t in range(1, len(s)):
        s[t] = phi * s[t - 1] + rng.normal()
    assert half_life(s) == pytest.approx(np.log(2) / -np.log(phi), rel=0.1)


def test_cointegration_selection_finds_true_pair_and_controls_false_discoveries():
    px, sectors = synthetic_prices()
    pairs, table = cointegration_pairs(np.log(px.iloc[:500]), sectors, q=0.05, max_pairs=10)
    names = {frozenset((p.y, p.x)) for p in pairs}
    assert frozenset(("A1", "A2")) in names
    assert len(pairs) <= 2  # random-walk pairs should (almost) never survive the FDR control


def test_rank_selection_admits_more_pairs_than_fdr():
    px, sectors = synthetic_prices(seed=11)
    fdr, _ = cointegration_pairs(np.log(px.iloc[:500]), sectors, mode="fdr")
    rank, _ = cointegration_pairs(np.log(px.iloc[:500]), sectors, mode="rank", p_max=0.5)
    assert len(rank) >= len(fdr)


def test_kalman_tracks_drifting_hedge_ratio():
    rng = np.random.default_rng(2)
    n = 3000
    x = np.cumsum(rng.normal(0, 0.02, n)) + 5
    beta = np.linspace(0.8, 1.4, n)
    y = 0.3 + beta * x + rng.normal(0, 0.01, n)
    _, b_pred, _, _ = kalman_hedge(y, x, [0.3, 0.8], delta=1e-5, r=1e-4)
    assert np.mean(np.abs(b_pred[-500:] - beta[-500:])) < 0.03


def test_signal_state_machine():
    z = np.array([0, 2.5, 1.0, 0.4, -0.3, -2.2, -1.0, -0.2, 5.0, 2.5, 0])
    pos = signal_path(z, entry=2.0, exit_=0.5, stop=4.0)
    # short at 2.5, cover below 0.5; long at -2.2, exit above -0.5; everything is closed on the last day
    # z = 5.0 is beyond the stop, so no entry; z = 2.5 afterwards is a valid new short entry
    assert pos.tolist() == [0, -1, -1, 0, 0, 1, 1, 0, 0, -1, 0]


def test_stop_loss_blocks_reentry():
    z = np.array([0, 2.5, 4.5, 3.0, 2.5, 0.0])
    assert signal_path(z, 2.0, 0.5, 4.0).tolist() == [0, -1, 0, 0, 0, 0]


@pytest.mark.parametrize("hedge", ["static", "kalman"])
def test_backtest_has_no_lookahead(hedge):
    px, sectors = synthetic_prices(seed=3)
    cfg = Config(formation_days=250, trade_days=100, hedge=hedge, max_pairs=3, selection="rank", p_max=0.2)
    base = run_backtest(px, sectors, cfg).returns
    cut = px.index[600]
    shocked = px.copy()
    rng = np.random.default_rng(9)
    shocked.loc[shocked.index > cut] *= np.exp(rng.normal(0, 0.05, shocked.loc[shocked.index > cut].shape))
    alt = run_backtest(shocked, sectors, cfg).returns
    before = base.index <= cut
    np.testing.assert_allclose(base[before].to_numpy(), alt[before].to_numpy(), atol=1e-12)
    assert not np.allclose(base[~before].to_numpy(), alt[~before].to_numpy())


def test_metrics_basics():
    r = pd.Series([0.01, -0.02, 0.03, -0.01, 0.0, 0.02], index=pd.bdate_range("2020-01-01", periods=6))
    assert metrics.max_drawdown(r) == pytest.approx(-0.02, abs=1e-9)  # 1.01 -> 0.9898
    assert metrics.probabilistic_sharpe(0.1, 500, 0.0, 3.0, sr_bench=0.1) == pytest.approx(0.5)
    assert metrics.expected_max_sharpe(0.01, 100) > metrics.expected_max_sharpe(0.01, 10) > 0


def test_deflated_sharpe_penalises_many_trials():
    rng = np.random.default_rng(4)
    r = rng.normal(0.0005, 0.01, 2000)
    few = metrics.deflated_sharpe(r, rng.normal(0, 0.02, 3))["dsr"]
    many = metrics.deflated_sharpe(r, rng.normal(0, 0.02, 300))["dsr"]
    assert many < few
