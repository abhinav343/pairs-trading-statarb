# Statistical arbitrage: does pairs trading still work, and how would you know?

![tests](https://github.com/abhinav343/pairs-trading-statarb/actions/workflows/tests.yml/badge.svg)

A research-grade pairs-trading pipeline on 50 large-cap US stocks in five sectors (2010–2025),
built to answer the question honestly rather than to produce a pretty backtest:

* **pair selection** by Engle–Granger cointegration tests, with the **multiple-testing problem**
  confronted directly (Benjamini–Hochberg false discovery rate) and an Ornstein–Uhlenbeck half-life filter;
* **hedge ratios** that are either static (formation-window OLS) or time-varying (**Kalman filter**);
* a **walk-forward backtest with no look-ahead**, enforced by a unit test that perturbs future prices.
  It includes transaction costs (5 bp per unit traded) and borrow costs (50 bp per year);
* **parameter selection in-sample (2011–2018), a single out-of-sample evaluation (2019–2025)**;
* honest inference: **block-bootstrap Sharpe intervals**, the **deflated Sharpe ratio**, and
  Newey–West CAPM alpha and beta.

![Equity curve](figures/equity_curve.png)

## Key results

**1. Most "cointegrated pairs" are statistical noise.** In a typical 12-month window, 13.0 of
223 same-sector pairs pass a naive 5% cointegration test, but **11.1 would pass by chance even if no
pair were cointegrated**. After Benjamini–Hochberg control at q = 5%, **22 of 30 windows have no
discoveries at all** (0.5 on average). With the selected 126-day formation
window, a strategy restricted to FDR-controlled pairs never trades out of sample.

![Multiple testing](figures/multiple_testing.png)

**2. The best in-sample configuration is consistent with luck.** Of 24 configurations (formation
length × entry and exit thresholds × hedge method), the winner (Kalman hedge, 126-day formation,
entry |z| = 2.5) has an in-sample Sharpe ratio of **0.25**, while the median configuration has
**−0.37**. Correcting for picking the best of 24 trials, the **deflated Sharpe ratio is 0.31**, far
from the 0.95 that would indicate a real edge.

**3. Out of sample (2019–2025, run once):**

| | Strategy (net) | Strategy (before costs) | Distance method (Gatev et al.) | SPY |
|---|---|---|---|---|
| Sharpe ratio | **0.16** [−0.70, 0.95] 95% CI | 0.27 | −0.54 [−1.17, 0.04] | 0.91 |
| Annual return / volatility | 0.3% / 1.8% | 0.5% / 1.8% | −0.8% / 1.5% | 17.4% / 19.8% |
| Max drawdown | −5.8% | −5.5% | −6.3% | −33.7% |
| CAPM β / alpha t-stat | 0.01 / 0.04 | 0.01 / 0.33 | 0.01 / −1.84 | — |

117 trades, 60% winners, median holding period 14 days. The strategy is genuinely market-neutral
(β ≈ 0, correlation 0.15), but **there is no statistically detectable alpha**: 35% of bootstrap
resamples have a Sharpe ratio ≤ 0. The classic distance method of Gatev, Goetzmann &
Rouwenhorst (2006), which earned large excess returns in 1962–2002, loses money after costs. This
matches the literature on the decay of pairs-trading profits as the strategy became crowded
(Do & Faff 2010).

**4. Static hedge ratios break down.** For example, with a 2015 formation window the KO/PEP
spread sat a median 2.6 formation standard deviations from its mean during 2016. The slow Kalman filter
(state-noise ratio δ = 10⁻⁷) adapts the hedge ratio and is the only family with positive in-sample Sharpe ratios
(`figures/parameter_grid.png`).

## Design details

* **No look-ahead.** Pairs, hedge ratios and spread statistics use the formation window only. The
  signal at the close of day t sets the position held over day t + 1. All positions close at the end of
  each 126-day trading window. `test_backtest_has_no_lookahead` shocks every price after a cut-off date
  and asserts that all returns up to that date are unchanged, for both hedge methods.
* **Positions**: dollar-neutral with gross exposure 1 per pair (w<sub>y</sub> = 1/(1+β),
  w<sub>x</sub> = −β/(1+β)). There are 10 equal slots, and unused slots hold cash at zero return, so
  returns are conservative. Hedge-ratio rebalancing is charged transaction costs.
* **Signals**: enter when |z| crosses the entry level, but never beyond the stop (|z| = 4); exit near
  zero; a stopped-out pair stays flat for the rest of the window.
* **δ was changed once during development**, from 10⁻⁵ to 10⁻⁷, after in-sample checks (2015–2016) showed
  that the faster filter absorbed the spread and never traded. That choice is not counted in the 24 trials.
* **Engle–Granger in both orientations**, keeping the smaller p-value with a Bonferroni factor of 2,
  because the test is not symmetric in y and x.
* **Deflated Sharpe ratio** (Bailey & López de Prado 2014): the probabilistic Sharpe ratio measured
  against the maximum Sharpe ratio expected from N trials under the null, using the dispersion of the
  24 in-sample Sharpe ratios and the skewness and kurtosis of returns.

| | |
|---|---|
| ![](figures/parameter_grid.png) | ![](figures/sharpe_bootstrap.png) |

![](figures/example_pair.png)

## Reproduce

```bash
pip install -r requirements-dev.txt
pytest -q                          # BH procedure, OU half-life, synthetic cointegration, Kalman tracking,
                                   # signal state machine, no-look-ahead, Sharpe statistics
python scripts/fetch_data.py       # daily adjusted closes from Yahoo Finance (not redistributed here)
python scripts/run_backtest.py     # ~15 min
```

## Limitations

* **Survivorship bias.** The universe is today's large caps, so firms that failed or were acquired
  since 2010 are missing. This biases results *towards* finding profitable pairs, which makes the
  null result more convincing, not less.
* Adjusted closes ignore intraday execution, short-sale constraints and hard-to-borrow fees beyond a
  flat rate.
* Only same-sector pairs and a small parameter grid are explored. Larger searches need correspondingly
  larger deflation.

## References

Engle & Granger 1987, Econometrica 55, 251 · Gatev, Goetzmann & Rouwenhorst 2006, RFS 19, 797 ·
Vidyamurthy 2004, *Pairs Trading* · Do & Faff 2010, FAJ 66(4), 83 · Benjamini & Hochberg 1995, JRSS B
57, 289 · Bailey & López de Prado 2012, J. Risk 15(2) (PSR); 2014, J. Portfolio Mgmt 40(5), 94 (DSR) ·
Politis & Romano 1994, JASA 89, 1303 · Newey & West 1987, Econometrica 55, 703 · Chan 2013,
*Algorithmic Trading* (Kalman hedge ratios) · Harvey, Liu & Zhu 2016, RFS 29, 5

---
Abhinav Gupta · MIT licence
