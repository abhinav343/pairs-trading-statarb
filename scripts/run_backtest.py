"""Research pipeline: parameter search in-sample, a single out-of-sample evaluation, and overfitting checks.

* In-sample (IS):      trading windows starting 2011-01 ... 2018-12   (parameter selection)
* Out-of-sample (OOS): trading windows starting 2019-01 ... 2025-12   (evaluated once, with the IS-best config)
* 24 configurations: formation {126, 252} days x entry z {1.5, 2.0, 2.5} x exit z {0.0, 0.5} x hedge {static, Kalman},
  all with rank-based pair selection; the strict Benjamini-Hochberg selection is evaluated as a comparison
* Multiple-testing diagnostics for every formation window (naive rejections vs. chance vs. FDR discoveries)
* Benchmarks: the Gatev et al. (2006) distance method and SPY buy-and-hold
* Deflated Sharpe ratio for the IS winner, using the dispersion of all 24 IS Sharpe ratios

Usage:  python scripts/run_backtest.py   (expects data/prices.csv from scripts/fetch_data.py)
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from statarb import metrics  # noqa: E402
from statarb.backtest import Config, run_backtest  # noqa: E402
from statarb.selection import cointegration_pairs  # noqa: E402
from statarb.universe import BENCHMARK, sector_of  # noqa: E402

FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
IS_START, IS_END, OOS_START, OOS_END = "2011-01-01", "2018-12-31", "2019-01-01", "2025-12-31"


def main():
    t0 = time.time()
    px = pd.read_csv(ROOT / "data" / "prices.csv", index_col=0, parse_dates=True).sort_index()
    sectors = sector_of()
    spy = px[BENCHMARK].pct_change()
    cache: dict = {}

    # ---------------------------------------------------------------- in-sample grid search
    grid = [Config(formation_days=f, entry_z=e, exit_z=x, hedge=h)
            for f, e, x, h in itertools.product((126, 252), (1.5, 2.0, 2.5), (0.0, 0.5), ("static", "kalman"))]
    is_rows = []
    for cfg in grid:
        res = run_backtest(px, sectors, cfg, start=IS_START, end=IS_END, selection_cache=cache)
        r = res.returns
        is_rows.append({"config": cfg.label(), **asdict(cfg), "sharpe": metrics.sharpe(r), "annual_return": metrics.annual_return(r),
                        "max_drawdown": metrics.max_drawdown(r), "n_trades": len(res.trades),
                        "sr_per_period": float(r.mean() / r.std(ddof=1))})
        print(f"  IS {cfg.label():45s} Sharpe {is_rows[-1]['sharpe']:6.2f}  trades {len(res.trades):4d}  ({time.time() - t0:.0f}s)", flush=True)
    is_table = pd.DataFrame(is_rows).sort_values("sharpe", ascending=False)
    is_table.to_csv(RES / "in_sample_grid.csv", index=False, float_format="%.4f")
    best = grid[[c.label() for c in grid].index(is_table.iloc[0]["config"])]
    print(f"IS winner: {best.label()}", flush=True)

    # ---------------------------------------------------------------- out-of-sample: run once
    is_best = run_backtest(px, sectors, best, start=IS_START, end=IS_END, selection_cache=cache)
    oos = run_backtest(px, sectors, best, start=OOS_START, end=OOS_END, selection_cache=cache)
    dist_cfg = replace(Config(), method="distance", entry_z=2.0, exit_z=0.0)
    dist_oos = run_backtest(px, sectors, dist_cfg, start=OOS_START, end=OOS_END, selection_cache=cache)
    dist_is = run_backtest(px, sectors, dist_cfg, start=IS_START, end=IS_END, selection_cache=cache)
    zero_cost = run_backtest(px, sectors, replace(best, cost_bps=0.0, borrow_bps_per_year=0.0), start=OOS_START,
                             end=OOS_END, selection_cache=cache)
    fdr_oos = run_backtest(px, sectors, replace(best, selection="fdr"), start=OOS_START, end=OOS_END, selection_cache=cache)
    mt = multiple_testing_table(px, sectors)

    spy_oos = spy.loc[oos.returns.index]
    spy_is = spy.loc[is_best.returns.index]
    dsr = metrics.deflated_sharpe(is_best.returns.to_numpy(), is_table["sr_per_period"].to_numpy())
    summary = {
        "universe": {"n_tickers": int(px.shape[1] - 1), "sectors": sorted(set(sectors.values()))},
        "in_sample": {"period": [IS_START, IS_END], "n_configs": len(grid), "best_config": best.label(),
                      "best": metrics.summary(is_best.returns, spy_is), "deflated_sharpe": dsr,
                      "median_sharpe_across_configs": float(is_table.sharpe.median()),
                      "distance_method": metrics.summary(dist_is.returns, spy_is, bootstrap=False)},
        "out_of_sample": {"period": [OOS_START, OOS_END], "strategy": metrics.summary(oos.returns, spy_oos),
                          "strategy_before_costs": metrics.summary(zero_cost.returns, spy_oos, bootstrap=False),
                          "distance_method": metrics.summary(dist_oos.returns, spy_oos),
                          "strict_fdr_selection": {**metrics.summary(fdr_oos.returns, spy_oos, bootstrap=False),
                                                   "n_trades": int(len(fdr_oos.trades)),
                                                   "pairs_selected_total": int(sum(w["n_pairs"] for w in fdr_oos.windows))},
                          "spy_buy_and_hold": metrics.summary(spy_oos, None, bootstrap=False),
                          "n_trades": int(len(oos.trades)),
                          "trade_win_rate": float((oos.trades["return"] > 0).mean()) if len(oos.trades) else None,
                          "median_holding_days": float(oos.trades["days"].median()) if len(oos.trades) else None},
        "multiple_testing": {"windows": int(len(mt)), "mean_candidates": float(mt.candidates.mean()),
                             "mean_naive_rejections": float(mt.naive.mean()), "mean_expected_by_chance": float(mt.expected_null.mean()),
                             "mean_bh_discoveries": float(mt.bh.mean()), "windows_with_zero_bh": int((mt.bh == 0).sum())},
        "pairs_per_window": [{"start": str(w["start"].date()), "n_pairs": w["n_pairs"], "pairs": w["pairs"]} for w in oos.windows],
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    oos.trades.to_csv(RES / "oos_trades.csv", index=False, float_format="%.5f")

    # ---------------------------------------------------------------- figures
    plot_equity(is_best, oos, dist_oos, spy, best)
    plot_grid(is_table)
    plot_example_pair(oos, px)
    plot_fdr(px, sectors, mt)
    plot_bootstrap(oos)
    print(json.dumps({k: summary[k] for k in ("in_sample", "out_of_sample")}, indent=1, default=str)[:4000])
    print(f"done in {time.time() - t0:.0f}s")


def plot_equity(is_res, oos_res, dist_oos, spy, cfg):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    r = pd.concat([is_res.returns, oos_res.returns])
    eq = (1 + r).cumprod()
    a1.plot(eq.index, eq, color="#2b6cb0", lw=1.6, label=f"pairs strategy ({cfg.hedge} hedge, net of costs)")
    d = (1 + dist_oos.returns).cumprod() * eq.loc[:dist_oos.returns.index[0]].iloc[-1]
    a1.plot(d.index, d, color="#d69e2e", lw=1.2, label="distance method (OOS)")
    s = (1 + spy.loc[r.index]).cumprod()
    ax_r = a1.twinx()
    ax_r.plot(s.index, s, color="0.6", lw=1, label="SPY (right axis)")
    ax_r.set_ylabel("SPY growth of $1", color="0.5")
    a1.axvline(pd.Timestamp(OOS_START), color="k", ls="--", lw=1)
    a1.text(pd.Timestamp(OOS_START), a1.get_ylim()[1], "  out-of-sample →", va="top", fontsize=9)
    a1.set_ylabel("growth of $1"); a1.legend(loc="upper left")
    a1.set_title("Walk-forward equity curve (parameters chosen on 2011–2018 only)")
    dd = eq / eq.cummax() - 1
    a2.fill_between(dd.index, dd, 0, color="#c05621", alpha=0.5)
    a2.set_ylabel("drawdown")
    fig.tight_layout(); fig.savefig(FIG / "equity_curve.png"); plt.close(fig)


def plot_grid(t):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, hedge in zip(axes, ("static", "kalman")):
        sub = t[t.hedge == hedge]
        piv = sub.pivot_table(index=["formation_days", "exit_z"], columns="entry_z", values="sharpe")
        im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [f"entry {c}" for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [f"F={i[0]}, exit {i[1]}" for i in piv.index])
        for (i, j), v in np.ndenumerate(piv.values):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9)
        ax.set_title(f"In-sample Sharpe, {hedge} hedge")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(FIG / "parameter_grid.png", bbox_inches="tight"); plt.close(fig)


def plot_example_pair(oos, px):
    if not oos.positions:
        return
    # the pair with the most trades in the OOS period
    counts = {k: int(np.sum(np.abs(np.diff(v["pos"].to_numpy())) > 0)) for k, v in oos.positions.items()}
    key = max(counts, key=counts.get)
    d = oos.positions[key]
    _, y, x = key
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    a1.plot(d.index, px.loc[d.index, y] / px.loc[d.index[0], y], label=y)
    a1.plot(d.index, px.loc[d.index, x] / px.loc[d.index[0], x], label=x)
    a1.set_ylabel("normalised price"); a1.legend(); a1.set_title(f"Example trading window: {y} / {x}")
    a2.plot(d.index, d["z"], color="k", lw=1)
    a2.fill_between(d.index, -4, 4, where=d["pos"] > 0, color="#2f855a", alpha=0.2, label="long spread")
    a2.fill_between(d.index, -4, 4, where=d["pos"] < 0, color="#c05621", alpha=0.2, label="short spread")
    for lvl in (oos.config.entry_z, -oos.config.entry_z):
        a2.axhline(lvl, color="0.5", ls="--", lw=0.8)
    a2.set_ylim(-4, 4); a2.set_ylabel("spread z-score"); a2.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "example_pair.png"); plt.close(fig)


def multiple_testing_table(px, sectors, formation=252, step=126):
    """For every formation window: candidates, naive rejections at 5%, the number expected by chance, BH discoveries."""
    logp = np.log(px)
    rows = []
    start = int(np.searchsorted(px.index, pd.Timestamp(IS_START)))
    for t0 in range(start, len(px) - 1, step):
        w = logp.iloc[t0 - formation: t0]
        w = w[[c for c in w.columns if c in sectors and w[c].notna().all()]]
        _, table = cointegration_pairs(w, sectors, q=0.05, max_pairs=1)
        rows.append({"end": px.index[t0 - 1], "candidates": len(table), "naive": int((table.p < 0.05).sum()),
                     "expected_null": 0.05 * len(table), "bh": int(table.bh_discovery.sum())})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "multiple_testing.csv", index=False, float_format="%.3f")
    return t


def plot_fdr(px, sectors, mt):
    """Why multiple-testing control matters."""
    window = np.log(px.loc["2018-01-01":"2018-12-31"]).dropna(axis=1)
    _, table = cointegration_pairs(window, sectors, q=0.05, max_pairs=50)
    p = np.sort(table["p"].to_numpy())
    n = len(p)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(np.arange(1, n + 1), p, "o", ms=3, color="#2b6cb0", label="Engle–Granger p-values (sorted)")
    a1.plot(np.arange(1, n + 1), 0.05 * np.arange(1, n + 1) / n, color="#c05621", label="Benjamini–Hochberg line, q = 0.05")
    a1.axhline(0.05, color="0.5", ls=":", label="naive 5% threshold")
    a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlabel("rank"); a1.set_ylabel("p-value")
    a1.set_title(f"2018 window: {int(np.sum(p < 0.05))} naive vs {int(table.bh_discovery.sum())} FDR-controlled pairs")
    a1.legend(fontsize=8)
    x = np.arange(len(mt))
    a2.bar(x - 0.2, mt.naive, width=0.4, color="#2b6cb0", label="naive rejections (p < 0.05)")
    a2.bar(x + 0.2, mt.bh, width=0.4, color="#c05621", label="Benjamini–Hochberg discoveries")
    a2.plot(x, mt.expected_null, "k--", label="expected by chance if no pair were cointegrated")
    a2.set_xticks(x[::2], [d.strftime("%Y-%m") for d in mt.end][::2], rotation=60, fontsize=7)
    a2.set_ylabel("pairs"); a2.legend(fontsize=8)
    a2.set_title("Every formation window, 2011–2025")
    fig.tight_layout(); fig.savefig(FIG / "multiple_testing.png"); plt.close(fig)


def plot_bootstrap(oos):
    bs = metrics.stationary_bootstrap_sharpe(oos.returns.to_numpy(), n_boot=3000)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.hist(bs, bins=60, color="#2b6cb0", alpha=0.7, density=True)
    ax.axvline(metrics.sharpe(oos.returns), color="k", lw=2, label=f"observed {metrics.sharpe(oos.returns):.2f}")
    ax.axvline(0, color="#c05621", ls="--", label=f"P(SR ≤ 0) = {np.mean(bs <= 0):.2f}")
    ax.set_xlabel("annualised Sharpe ratio"); ax.set_ylabel("density"); ax.legend()
    ax.set_title("Out-of-sample Sharpe: stationary block bootstrap")
    fig.tight_layout(); fig.savefig(FIG / "sharpe_bootstrap.png"); plt.close(fig)


if __name__ == "__main__":
    main()
