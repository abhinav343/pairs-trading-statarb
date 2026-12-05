"""Performance statistics, with an emphasis on honest inference about the Sharpe ratio.

* Stationary block bootstrap confidence intervals (Politis & Romano 1994)
* Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012): P(true SR > benchmark) given skew/kurtosis
* Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014): the PSR against the Sharpe ratio expected from the
  best of N independent trials under the null, i.e. a correction for selecting the best backtest
* CAPM alpha and beta with Newey-West (HAC) standard errors
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329


def sharpe(r: pd.Series | np.ndarray, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return float(np.sqrt(periods) * r.mean() / sd) if sd > 0 else float("nan")


def sortino(r, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(r, float)
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    return float(np.sqrt(periods) * r.mean() / downside) if downside > 0 else float("nan")


def max_drawdown(r) -> float:
    wealth = np.cumprod(1 + np.asarray(r, float))
    peak = np.maximum.accumulate(wealth)
    return float(np.min(wealth / peak - 1))


def annual_return(r, periods: int = TRADING_DAYS) -> float:
    r = np.asarray(r, float)
    return float(np.prod(1 + r) ** (periods / len(r)) - 1)


def annual_vol(r, periods: int = TRADING_DAYS) -> float:
    return float(np.std(r, ddof=1) * np.sqrt(periods))


def stationary_bootstrap_sharpe(r, n_boot: int = 2000, mean_block: int = 20, seed: int = 0) -> np.ndarray:
    """Sharpe ratios of stationary-bootstrap resamples (geometric block lengths, mean ``mean_block`` days)."""
    r = np.asarray(r, float)
    n = len(r)
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.empty(n, int)
        idx[0] = rng.integers(n)
        new_block = rng.random(n) < p
        starts = rng.integers(n, size=n)
        for t in range(1, n):
            idx[t] = starts[t] if new_block[t] else (idx[t - 1] + 1) % n
        out[b] = sharpe(r[idx])
    return out


def probabilistic_sharpe(sr_hat: float, n: int, skew: float, kurt: float, sr_bench: float = 0.0) -> float:
    """PSR on per-period (not annualised) Sharpe ratios. ``kurt`` is the full (non-excess) kurtosis."""
    denom = np.sqrt(1 - skew * sr_hat + (kurt - 1) / 4 * sr_hat**2)
    return float(stats.norm.cdf((sr_hat - sr_bench) * np.sqrt(n - 1) / denom))


def expected_max_sharpe(sr_variance: float, n_trials: int) -> float:
    """E[max SR] over N independent trials with true SR = 0 (per-period units)."""
    if n_trials < 2:
        return 0.0
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(r, trial_sharpes_per_period: np.ndarray) -> dict:
    r = np.asarray(r, float)
    sr = r.mean() / r.std(ddof=1)
    n_trials = len(trial_sharpes_per_period)
    sr0 = expected_max_sharpe(np.var(trial_sharpes_per_period, ddof=1), n_trials)
    sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
    return {"sr_per_period": float(sr), "sr0_per_period": sr0, "n_trials": n_trials,
            "dsr": probabilistic_sharpe(sr, len(r), sk, ku, sr0), "psr_vs_zero": probabilistic_sharpe(sr, len(r), sk, ku, 0.0)}


def capm(r: pd.Series, market: pd.Series, lags: int = 10) -> dict:
    df = pd.concat([r.rename("r"), market.rename("m")], axis=1).dropna()
    res = sm.OLS(df["r"], sm.add_constant(df["m"])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return {"alpha_annual": float(res.params["const"] * TRADING_DAYS), "alpha_t": float(res.tvalues["const"]),
            "beta": float(res.params["m"]), "beta_t": float(res.tvalues["m"]), "correlation": float(df.corr().iloc[0, 1])}


def summary(r: pd.Series, market: pd.Series | None = None, bootstrap: bool = True) -> dict:
    out = {"start": str(r.index[0].date()), "end": str(r.index[-1].date()), "days": int(len(r)),
           "annual_return": annual_return(r), "annual_vol": annual_vol(r), "sharpe": sharpe(r),
           "sortino": sortino(r), "max_drawdown": max_drawdown(r), "hit_rate_days": float(np.mean(r[r != 0] > 0)) if (r != 0).any() else float("nan"),
           "skew": float(stats.skew(r)), "excess_kurtosis": float(stats.kurtosis(r))}
    out["calmar"] = out["annual_return"] / abs(out["max_drawdown"]) if out["max_drawdown"] < 0 else float("nan")
    if bootstrap:
        bs = stationary_bootstrap_sharpe(r.to_numpy())
        out["sharpe_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out["p_sharpe_le_0_bootstrap"] = float(np.mean(bs <= 0))
    if market is not None:
        out.update(capm(r, market))
    return out
