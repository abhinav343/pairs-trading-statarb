"""Walk-forward pairs-trading backtest.

Timeline (no look-ahead):
  * every ``trade_days`` days a new formation window of ``formation_days`` ends at day t0 - 1;
  * pairs and parameters are estimated on the formation window only;
  * during the trading window [t0, t0 + trade_days) the signal at the close of day t sets the position held
    over day t + 1, so returns are earned strictly after the information used to trade;
  * all open positions are closed at the end of the trading window.

Each pair holds a dollar-neutral position with gross exposure 1:  w_y = 1 / (1 + beta), w_x = -beta / (1 + beta)
(long the spread), or the negative (short the spread). The book is split equally across ``max_pairs`` slots;
unused slots sit in cash (earning zero, which makes returns conservative).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .kalman import kalman_hedge
from .selection import Pair, cointegration_pairs, distance_pairs


@dataclass
class Config:
    formation_days: int = 252
    trade_days: int = 126
    entry_z: float = 2.0
    exit_z: float = 0.5
    stop_z: float = 4.0
    max_pairs: int = 10
    hedge: str = "static"          # "static" (formation OLS) or "kalman"
    method: str = "cointegration"  # or "distance"
    selection: str = "rank"        # "rank": best p-values below p_max; "fdr": Benjamini-Hochberg at fdr_q
    p_max: float = 0.05
    fdr_q: float = 0.05
    cost_bps: float = 5.0          # per unit of traded notional (commission + half-spread + impact)
    borrow_bps_per_year: float = 50.0
    kalman_delta: float = 1e-7     # slow enough that the intercept does not absorb the spread itself

    def label(self) -> str:
        return (f"{self.method}|{self.selection}|F{self.formation_days}|in{self.entry_z}|out{self.exit_z}|{self.hedge}")


@dataclass
class BacktestResult:
    config: Config
    returns: pd.Series                       # daily portfolio returns (net of costs)
    gross_returns: pd.Series
    trades: pd.DataFrame
    windows: list = field(default_factory=list)
    positions: dict = field(default_factory=dict)


def signal_path(z: np.ndarray, entry: float, exit_: float, stop: float) -> np.ndarray:
    """State machine: +1 long spread, -1 short spread, 0 flat. A stopped-out pair stays flat for the window."""
    pos = np.zeros(len(z))
    cur, stopped = 0, False
    for t, zt in enumerate(z):
        if not np.isfinite(zt):
            pos[t] = cur
            continue
        if cur == 0 and not stopped:
            if entry < zt < stop:          # never open a position already beyond the stop level
                cur = -1
            elif -stop < zt < -entry:
                cur = 1
        elif cur != 0:
            if abs(zt) > stop:
                cur, stopped = 0, True
            elif (cur == -1 and zt < exit_) or (cur == 1 and zt > -exit_):
                cur = 0
        pos[t] = cur
    pos[-1] = 0  # forced close at the end of the window
    return pos


def _pair_zscore(pair: Pair, logy, logx, form_logy, form_logx, cfg: Config):
    if cfg.method == "distance":
        # spread of normalised prices relative to formation start
        ny = np.exp(logy - form_logy[0]); nx = np.exp(logx - form_logx[0])
        s = ny - nx
        return (s - pair.spread_mean) / pair.spread_std, np.full(len(s), 1.0)
    if cfg.hedge == "kalman":
        # warm the filter on the formation window, then continue into the trading window
        y_all = np.concatenate([form_logy, logy]); x_all = np.concatenate([form_logx, logx])
        r = np.var(form_logy - pair.beta * form_logx - pair.alpha, ddof=1)
        _, b_pred, e, S = kalman_hedge(y_all, x_all, [pair.alpha, pair.beta], delta=cfg.kalman_delta, r=r)
        n = len(logy)
        return e[-n:] / np.sqrt(S[-n:]), np.clip(b_pred[-n:], 0.05, 20)
    s = logy - pair.beta * logx - pair.alpha
    return (s - pair.spread_mean) / pair.spread_std, np.full(len(s), pair.beta)


def run_backtest(prices: pd.DataFrame, sectors: dict[str, str], cfg: Config, start: str | None = None,
                 end: str | None = None, selection_cache: dict | None = None) -> BacktestResult:
    px = prices.copy()
    rets = px.pct_change()
    logp = np.log(px)
    dates = px.index
    first = cfg.formation_days
    if start is not None:
        first = max(first, int(np.searchsorted(dates, pd.Timestamp(start))))
    last = len(dates) if end is None else int(np.searchsorted(dates, pd.Timestamp(end), side="right"))

    port_net = pd.Series(0.0, index=dates)
    port_gross = pd.Series(0.0, index=dates)
    active = pd.Series(False, index=dates)
    trades, windows, positions = [], [], {}
    cost = cfg.cost_bps / 1e4
    borrow = cfg.borrow_bps_per_year / 1e4 / 252

    for t0 in range(first, last - 1, cfg.trade_days):
        t1 = min(t0 + cfg.trade_days, last)
        form = slice(t0 - cfg.formation_days, t0)
        # tradeable universe: complete history over formation and trading windows
        ok = px.iloc[t0 - cfg.formation_days: t1].notna().all()
        names = [c for c in px.columns if ok[c] and c in sectors]
        key = (cfg.method, cfg.selection, cfg.formation_days, t0, cfg.max_pairs, cfg.fdr_q, cfg.p_max)
        if selection_cache is not None and key in selection_cache:
            pairs = selection_cache[key]
        else:
            if cfg.method == "distance":
                pairs = distance_pairs(px.iloc[form][names], sectors, cfg.max_pairs)
            else:
                pairs, _ = cointegration_pairs(logp.iloc[form][names], sectors, cfg.fdr_q, cfg.max_pairs,
                                               mode=cfg.selection, p_max=cfg.p_max)
            if selection_cache is not None:
                selection_cache[key] = pairs
        windows.append({"start": dates[t0], "end": dates[t1 - 1], "n_pairs": len(pairs),
                        "pairs": [f"{p.y}/{p.x}" for p in pairs]})
        active.iloc[t0:t1] = True
        for p in pairs:
            ly, lx = logp[p.y].iloc[t0:t1].to_numpy(), logp[p.x].iloc[t0:t1].to_numpy()
            z, beta_t = _pair_zscore(p, ly, lx, logp[p.y].iloc[form].to_numpy(), logp[p.x].iloc[form].to_numpy(), cfg)
            pos = signal_path(z, cfg.entry_z, cfg.exit_z, cfg.stop_z)
            # weights decided at close t, held over day t+1
            wy, wx = 1.0 / (1.0 + beta_t), -beta_t / (1.0 + beta_t)
            pos_held = np.concatenate([[0.0], pos[:-1]])
            wy_h, wx_h = np.concatenate([[wy[0]], wy[:-1]]), np.concatenate([[wx[0]], wx[:-1]])
            ry, rx = rets[p.y].iloc[t0:t1].to_numpy(), rets[p.x].iloc[t0:t1].to_numpy()
            gross = pos_held * (wy_h * ry + wx_h * rx)
            # trading costs on changes in dollar holdings (position changes and hedge-ratio rebalancing)
            hold_y, hold_x = pos * wy, pos * wx
            dy = np.abs(np.diff(np.concatenate([[0.0], hold_y]))); dx = np.abs(np.diff(np.concatenate([[0.0], hold_x])))
            tc = cost * (dy + dx)                     # trades execute at the close of the day they are decided
            short_leg = np.where(pos_held > 0, np.abs(wx_h), np.where(pos_held < 0, np.abs(wy_h), 0.0))
            net = gross - tc - borrow * short_leg
            idx = dates[t0:t1]
            port_gross.loc[idx] += gross / cfg.max_pairs
            port_net.loc[idx] += net / cfg.max_pairs
            positions[(dates[t0], p.y, p.x)] = pd.DataFrame({"z": z, "pos": pos, "beta": beta_t}, index=idx)
            # trade log: entries and exits
            changes = np.flatnonzero(np.diff(np.concatenate([[0], pos])) != 0)
            open_t = None
            for c in changes:
                if pos[c] != 0 and open_t is None:
                    open_t = c
                elif open_t is not None:
                    pnl = np.prod(1 + net[open_t: c + 1]) - 1   # entry cost .. exit cost
                    trades.append({"pair": f"{p.y}/{p.x}", "sector": p.sector, "entry": idx[open_t], "exit": idx[c],
                                   "side": int(pos[open_t]), "days": int(c - open_t), "return": float(pnl)})
                    open_t = c if pos[c] != 0 else None
    sel = active[active].index
    return BacktestResult(cfg, port_net.loc[sel], port_gross.loc[sel], pd.DataFrame(trades), windows, positions)
