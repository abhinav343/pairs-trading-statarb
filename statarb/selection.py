"""Pair selection on a formation window.

Cointegration approach (Engle & Granger 1987; Vidyamurthy 2004):
  1. For every same-sector pair, run the Engle-Granger two-step test in both orientations and keep the
     smaller p-value with a Bonferroni factor of 2 (the test is not symmetric).
  2. Either control the false discovery rate across all candidate pairs with Benjamini-Hochberg (1995)
     (``mode="fdr"``), or rank candidates by p-value and keep the best ones below ``p_max`` (``mode="rank"``,
     the usual practitioner approach). With ~200 candidates per window a 5% threshold admits ~10 spurious
     "cointegrated" pairs by chance, and on real data strict FDR control usually leaves almost none; the
     backtest compares both.
  3. Keep pairs whose spread mean-reverts on a tradeable time scale (OU half-life between 3 and 60 days).

Distance approach (Gatev, Goetzmann & Rouwenhorst 2006), used as a benchmark:
  pick the pairs with the smallest sum of squared differences between normalised price paths.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint


@dataclass
class Pair:
    y: str
    x: str
    beta: float           # hedge ratio on log prices: spread = log y - beta log x - alpha
    alpha: float
    spread_mean: float
    spread_std: float
    half_life: float
    pvalue: float
    sector: str = ""


def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Intercept and slope of y = a + b x."""
    X = np.column_stack([np.ones_like(x), x])
    a, b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(a), float(b)


def half_life(spread: np.ndarray) -> float:
    """Ornstein-Uhlenbeck half-life from the AR(1) regression  d s_t = c + phi s_{t-1} + e_t."""
    s = np.asarray(spread)
    _, phi = ols(np.diff(s), s[:-1])
    if phi >= 0:
        return np.inf
    return float(-np.log(2) / np.log1p(phi))


def benjamini_hochberg(pvalues: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Boolean mask of discoveries controlling the false discovery rate at level q."""
    p = np.asarray(pvalues)
    n = len(p)
    if n == 0:
        return np.zeros(0, bool)
    order = np.argsort(p)
    thresh = q * np.arange(1, n + 1) / n
    passed = p[order] <= thresh
    k = np.max(np.nonzero(passed)[0]) + 1 if passed.any() else 0
    mask = np.zeros(n, bool)
    mask[order[:k]] = True
    return mask


def candidate_pairs(log_px: pd.DataFrame, sectors: dict[str, str]):
    cols = [c for c in log_px.columns if c in sectors]
    for a, b in itertools.combinations(sorted(cols), 2):
        if sectors[a] == sectors[b]:
            yield a, b, sectors[a]


def cointegration_pairs(log_px: pd.DataFrame, sectors: dict[str, str], q: float = 0.05, max_pairs: int = 10,
                        hl_bounds=(3.0, 60.0), mode: str = "fdr", p_max: float = 0.05) -> tuple[list[Pair], pd.DataFrame]:
    """Select up to ``max_pairs`` cointegrated pairs. Returns the pairs and the full test table."""
    rows = []
    for a, b, sec in candidate_pairs(log_px, sectors):
        ya, yb = log_px[a].to_numpy(), log_px[b].to_numpy()
        p_ab = coint(ya, yb, trend="c", autolag="AIC")[1]
        p_ba = coint(yb, ya, trend="c", autolag="AIC")[1]
        y, x, p = (a, b, p_ab) if p_ab <= p_ba else (b, a, p_ba)
        rows.append({"y": y, "x": x, "sector": sec, "p_raw": p, "p": min(1.0, 2 * p)})
    table = pd.DataFrame(rows)
    if table.empty:
        return [], table
    table["bh_discovery"] = benjamini_hochberg(table["p"].to_numpy(), q)
    eligible = table[table.bh_discovery] if mode == "fdr" else table[table.p < p_max]
    pairs = []
    for _, r in eligible.sort_values("p").iterrows():
        y, x = log_px[r.y].to_numpy(), log_px[r.x].to_numpy()
        alpha, beta = ols(y, x)
        spread = y - beta * x - alpha
        hl = half_life(spread)
        if beta <= 0 or not (hl_bounds[0] <= hl <= hl_bounds[1]):
            continue
        pairs.append(Pair(r.y, r.x, beta, alpha, float(spread.mean()), float(spread.std(ddof=1)), hl, float(r.p), r.sector))
        if len(pairs) >= max_pairs:
            break
    return pairs, table


def distance_pairs(px: pd.DataFrame, sectors: dict[str, str], max_pairs: int = 10) -> list[Pair]:
    """Gatev et al. (2006): smallest sum of squared deviations between prices normalised to 1 at the start.
    The 'spread' is the difference of normalised prices, traded with beta = 1 in dollar terms."""
    norm = px / px.iloc[0]
    scored = []
    for a, b, sec in candidate_pairs(px, sectors):
        d = (norm[a] - norm[b]).to_numpy()
        scored.append((float(np.sum(d**2)), a, b, sec, d))
    scored.sort(key=lambda t: t[0])
    out = []
    for ssd, a, b, sec, d in scored[:max_pairs]:
        out.append(Pair(a, b, 1.0, 0.0, float(d.mean()), float(d.std(ddof=1)), half_life(d), float("nan"), sec))
    return out
